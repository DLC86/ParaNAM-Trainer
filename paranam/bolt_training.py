"""Run Bolt, a C++/Vulkan trainer, as an optional training engine.

Bolt is a separate program (external/bolt-trainer, GPL-3.0), built by packaging/build_bolt.py and shipped with the app,
which never links or imports it.
The two only share the files of the job folder: Bolt reads spec.json and fast-cpu-template.json, obeys command.json and
writes progress.json, its checkpoint and the best model in member-0. In a static batch each capture has its own folder,
bolt-0, bolt-1... This worker starts it, copies its output to the log and publishes the final models with the same
metadata as the other engines.
"""
from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from filelock import FileLock

CHECKPOINT = "pnam-resume.bin"
BUNDLED = Path(__file__).resolve().parent / "bolt" / ("bolt.exe" if sys.platform == "win32" else "bolt")
UNAVAILABLE = "This installation does not include Bolt. To use your own build, set PARANAM_BOLT to its full path."
# What a static batch shows of the capture that Bolt is training (its status and exports are decided here).
MIRRORED = ("device", "device_name", "epoch", "completed_epoch", "epochs", "train_batches", "batches_completed",
            "batch_fraction", "iterations_per_second", "eta", "global_step", "best_esr", "esr_history", "resume_available")


def program():
    """The Bolt executable chosen with PARANAM_BOLT, otherwise the bundled one, then PATH; None if there is none."""
    chosen = os.environ.get("PARANAM_BOLT")
    if chosen:
        return Path(chosen).resolve() if Path(chosen).is_file() else None
    if BUNDLED.is_file():
        return BUNDLED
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


def _environment():
    """Linux: PyInstaller puts the app's libraries first; Bolt must load the system's Vulkan drivers with their own."""
    environment = dict(os.environ)
    if sys.platform == "linux" and getattr(sys, "frozen", False):
        original = environment.pop("LD_LIBRARY_PATH_ORIG", None)
        environment.pop("LD_LIBRARY_PATH", None)
        if original:
            environment["LD_LIBRARY_PATH"] = original
    return environment


def _options():
    return dict(env=_environment(), creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                preexec_fn=_die_with_parent if sys.platform == "linux" else None)


def unsupported(spec):
    """Settings that Bolt does not know and would silently ignore. Whatever it knows and refuses, `bolt check` reports."""
    loss, options = spec["model"].get("loss", {}), spec["preferences"].get("advanced_training", {})
    static = spec.get("static_captures")
    rules = (
        (static and options.get("a2_flavor", "packed") != "packed", "static models with only Full or Lite"),
        (spec["model"].get("net", {}).get("config", {}).get("trainable_ir_taps"), "the trainable IR"),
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
    from .training import job_progress
    from .workspace import read_json

    job = Path(job).resolve()
    spec = read_json(job / "spec.json")
    project = Path(spec["project"])
    executable = program()
    if executable is None:
        raise RuntimeError(UNAVAILABLE)
    refuse_unsupported(spec)

    def progress_write(**changes):
        from nam.capture.project import atomic_write_json
        progress = job_progress(job)
        progress.update(changes)
        atomic_write_json(job / "progress.json", progress)
        return progress

    (project / "training").mkdir(parents=True, exist_ok=True)
    with FileLock(str(project / "training" / "worker.lock"), timeout=0):
        progress_write(status="running", message="Preparing Bolt training", device="vulkan", device_name="Bolt", eta=None)
        if spec.get("static_captures"):
            run_static(executable, job, spec, project, progress_write)
        elif train(executable, job, spec, project, job) == "completed":
            publish(job, spec, progress_write)


def train(executable, job, spec, project, folder):
    """Run Bolt on one job folder (the job itself, or the part of a static batch) up to the end or a pause."""
    from .training import job_progress, requested_total_epochs

    problem = check(executable, folder, project)
    if problem:
        raise ValueError(f"Bolt cannot train this job: {problem}")
    epochs = requested_total_epochs(job, spec)
    process = subprocess.Popen([str(executable), "train", str(folder), "--epochs", str(epochs)], cwd=project,
                               stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, encoding="utf-8", errors="replace", **_options())
    tied = _stop_with_parent(process)  # noqa: F841 - the handle must live as long as the training
    last = ""
    for line in process.stdout:
        print(line, end="", flush=True)
        last = line.strip() or last
    code = process.wait()
    progress = job_progress(folder)
    state = progress.get("status")
    if code or state not in ("completed", "paused", "stopped"):
        raise RuntimeError(progress.get("error") or last or f"Bolt ended with code {code}")
    return state


def static_part(job, spec, member):
    """The folder where Bolt trains one capture of a static batch: the same frozen job, with that capture only."""
    from .fast_cpu_training import save
    from .workspace import read_json

    folder = job / f"bolt-{member}"
    template = read_json(job / "fast-cpu-template.json")
    capture = spec["static_captures"][member]
    paths = template["capture_paths"][capture["id"]]
    part = copy.deepcopy(spec)
    part["static_captures"] = [capture]
    for split in ("train", "validation", "train_evaluation"):
        if split in part["data"]:
            # Bolt wants "params" in every row; a static capture has none.
            part["data"][split] = [{"params": {}, **row} for row in part["data"][split] if row["y_path"] in paths]
    # Static recipes always use MSE and the validation ESR, like the other engines: the parametric choices are hidden.
    part["learning"] = dict(part.get("learning", {}), waveform_loss="mse")
    part["preferences"]["advanced_training"]["checkpoint_method"] = "validation"
    save(folder / "spec.json", part)
    save(folder / "fast-cpu-template.json", template)
    return folder


@contextmanager
def mirrored(job, folder, member, progress_write):
    """While Bolt trains a part, show its progress in the job and pass the job's pause and stop requests on to it."""
    from . import member_control
    from .fast_cpu_training import save
    from .training import job_progress
    from .workspace import read_json

    finished = threading.Event()
    others = sum(float(read_json(path, {}).get("elapsed") or 0) for path in job.glob("bolt-*/progress.json")
                 if path.parent != folder)

    def update():
        progress = job_progress(folder)
        changes = {key: progress[key] for key in MIRRORED if key in progress}
        saved = read_json(folder / "resume-0.json", {})
        if saved and saved != read_json(job / f"resume-{member}.json", {}):
            save(job / f"resume-{member}.json", saved)
        progress_write(member=member, esr_history_member=member, elapsed=others + float(progress.get("elapsed") or 0),
                       **changes)
        action = member_control.action(job, member)
        # Bolt drops a request that was there before it started, so it is written again until it is obeyed.
        if action in ("pause", "stop") and not (folder / "command.json").exists():
            save(folder / "command.json", dict(action=action))

    def follow():
        while not finished.wait(.25):
            try:
                update()
            except (OSError, ValueError) as error:  # a file being replaced: try again on the next round
                print(f"Bolt progress: {error}", flush=True)

    follower = threading.Thread(target=follow, daemon=True)
    follower.start()
    try:
        yield
    finally:
        finished.set()
        follower.join()
    update()


def run_static(executable, job, spec, project, progress_write):
    """One independent model for each capture, one after the other. Bolt trains a single capture at a time."""
    from . import member_control
    from .training import job_progress, requested_total_epochs
    from .training_log import member_marker
    from .workspace import read_json

    captures = spec["static_captures"]
    progress_write(members=len(captures), batch_size=spec["preferences"]["batch_size"])

    def done(member):
        return int(read_json(job / f"resume-{member}.json", {}).get("completed_epoch") or 0)

    for member, capture in enumerate(captures):
        if str(member) in member_control.holds(job):
            continue
        epochs = requested_total_epochs(job, spec)
        completed = list(job_progress(job).get("completed_members", []))
        if member in completed:
            if done(member) >= epochs:
                continue
            completed.remove(member)
        print(member_marker(member), end="", flush=True)
        folder = static_part(job, spec, member)
        saved = job_progress(folder)
        progress_write(member=member, completed_members=completed, epochs=epochs, message=f"Bolt: {capture['name']}",
                       epoch=done(member), completed_epoch=done(member), batch_fraction=0, eta=None,
                       best_esr=saved.get("best_esr"), best_train_esr=None,
                       esr_history=saved.get("esr_history", []), esr_history_member=member)
        with mirrored(job, folder, member, progress_write):
            state = train(executable, job, spec, project, folder)
        if state == "completed":
            publish(job, spec, progress_write, member, folder)
        elif read_json(job / "command.json", {}).get("action"):  # the whole batch, not this capture only
            progress_write(status=state, eta=None, batch_fraction=0)
            return
    incomplete = member_control.pending(job, spec, job_progress(job))
    state = member_control.terminal_status(job, incomplete)
    if state != "completed":
        epoch = done(incomplete[0])
        progress_write(member=incomplete[0], epoch=epoch, completed_epoch=epoch, batch_fraction=0)
    progress_write(status=state, completed_at=time.time() if state == "completed" else None, eta=0,
                   message="Bolt training " + state)


def publish(job, spec, progress_write, member=0, folder=None):
    """Export the best model like the native engines do: same name, folder, loudness, gain and provenance."""
    from .export_metadata import finalize_native_export
    from .fast_cpu_training import save
    from .model_names import model_basename
    from .workspace import read_json

    capture = spec["static_captures"][member] if spec.get("static_captures") else None
    progress = progress_write(message="Calculating export loudness and gain")
    best = (folder or job) / "member-0" / ("model.nam" if capture else "model_parametric.pnam")
    model = read_json(best)
    model["metadata"].setdefault("training", {})["backend"] = "Bolt"
    model = finalize_native_export(model, spec, member)
    root = Path(spec.get("models_directory") or Path(spec["project"]) / "models" / job.name)
    target = root / (model_basename(model["metadata"].get("name") or "ParaNAM", "ParaNAM") + best.suffix)
    exports = dict(progress.get("member_exports", {}))
    if capture and any(path == str(target) for key, path in exports.items() if key != str(member)):
        target = root / capture["id"] / target.name  # two captures with the same name
    save(target, model)
    exports[str(member)] = str(target)
    results = dict(progress.get("member_results", {}))
    results[str(member)] = dict(completed_at=time.time(), completed_epoch=progress.get("completed_epoch"),
                                best_esr=progress.get("best_esr"), best_train_esr=None,
                                esr_history=progress.get("esr_history", []))
    changes = dict(completed_members=sorted({*progress.get("completed_members", []), member}), member_results=results,
                   export=str(target), member_exports=exports, exports=[exports[key] for key in sorted(exports, key=int)])
    if not capture:
        changes.update(status="completed", completed_at=time.time(), eta=0, message="Bolt training completed")
    progress_write(**changes)
