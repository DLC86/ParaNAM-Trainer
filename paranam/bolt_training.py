"""Run Bolt, a C++/Vulkan trainer: the engine of the GPU and CPU devices on this computer.

Bolt is a separate program (GPL-3.0) that this app starts and never links or imports.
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
UNAVAILABLE = ("This installation does not include Bolt, the training engine. "
               "To use your own build, set PARANAM_BOLT to its full path.")
# What a static batch shows of the capture that Bolt is training (its status and exports are decided here).
MIRRORED = ("device_name", "epoch", "completed_epoch", "epochs", "train_batches", "batches_completed",
            "batch_fraction", "iterations_per_second", "eta", "global_step", "best_esr", "esr_history", "resume_available")

NO_GRAPHICS_CARD = 4  # exit code of Bolt


class NoGraphicsCard(RuntimeError):
    """No graphics card of this computer can train."""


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


def checkpoint_path(job, member=0):
    """Where Bolt keeps the state of a member: a static capture has a folder of its own."""
    part = Path(job) / f"bolt-{member}" / CHECKPOINT
    return part if part.is_file() else Path(job) / CHECKPOINT


def has_state(job):
    """This job has a Bolt checkpoint, which no other engine can read."""
    job = Path(job)
    return (job / CHECKPOINT).is_file() or any(job.glob(f"bolt-*/{CHECKPOINT}"))


def trains(job, spec):
    """Does Bolt train this local job? Both GPU and CPU are Bolt, also for a job that an earlier engine started: its
    checkpoint is converted. Only what Bolt has no module for yet goes on with the engine that started it."""
    from .bolt_convert import only_old_engine
    if local_device(spec) not in ("gpu", "cpu"):
        return False
    started = any(Path(job).glob("resume-*.ckpt*")) or spec.get("restore_colab_checkpoint")
    # Old ensemble members have independent legacy checkpoint layouts. P9’s
    # single-job conversion cannot migrate them until that route is validated.
    legacy_ensemble = spec["preferences"].get("mode") == "active_learning"
    return has_state(job) or not (started and (only_old_engine(spec) or legacy_ensemble))


def local_device(spec):
    """The device of this job, with the old names and Auto resolved."""
    from .fast_cpu_options import migrate_preferences
    preferences = dict(spec.get("preferences", {}))
    migrate_preferences(preferences)
    return preferences["device"]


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
    options = spec["preferences"].get("advanced_training", {})
    active = spec["preferences"].get("mode") == "active_learning"
    # The existing scorer compares both widths and needs a local editable
    # capture project. Cloud rounds require a separate transfer protocol.
    active_unsupported = active and (local_device(spec) not in ("gpu", "cpu")
                                     or spec.get("static_captures")
                                     or options.get("a2_flavor", "packed") != "packed"
                                     or spec.get("members", 1) < 2)
    rules = (
        (spec["model"].get("net", {}).get("config", {}).get("trainable_ir_taps") and not spec.get("static_captures"), "trainable IR outside static A2"),
        (active_unsupported, "active learning outside a local Full + Lite ensemble"),
        (options.get("a2_activation", "LeakyReLU") not in ("LeakyReLU", "Fasttanh"), "this A2 activation"),
    )
    return [name for condition, name in rules if condition]


def refuse_unsupported(spec):
    if names := unsupported(spec):
        raise ValueError("Bolt does not support " + ", ".join(names) + ". Change these settings or choose another training device.")
    from .bolt_module_options import module_problem
    learning = spec.get("learning", {})
    if problem := module_problem(learning.get("bolt_modules", {}), learning.get("waveform_loss", "mse")):
        raise ValueError(problem)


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
    from .bolt_convert import convert
    from .training import job_progress
    from .training_queue import complete_old_snapshot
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
        if spec["preferences"].get("mode") == "active_learning" and job_progress(job).get("status") == "needs_captures":
            return  # The queue must freeze the next round after the proposed captures.
        progress_write(status="running", message="Preparing Bolt training", device_name="Bolt", eta=None,
                       device="cpu" if local_device(spec) == "cpu" else "vulkan")
        complete_old_snapshot(job, spec)
        spec = convert(job, spec, executable, project)
        with answering_exports(job, spec):
            if spec.get("static_captures"):
                run_static(executable, job, spec, project, progress_write)
                return
            if spec["preferences"].get("mode") == "active_learning":
                run_ensemble(executable, job, spec, project, progress_write)
                return
            state = train(executable, job, spec, project, job)
        if state == "completed":
            publish(job, spec, progress_write)


def finish_writing(folder):
    """Windows: Bolt cannot replace a file while someone reads it, and leaves the last version next to it."""
    from .fast_cpu_training import save
    for name in ("progress.json", "resume-0.json"):
        left = Path(folder) / (name + ".tmp")
        try:
            value = json.loads(left.read_text(encoding="utf-8"))
        except (OSError, ValueError):  # nothing left, or Bolt was killed while writing it
            continue
        save(Path(folder) / name, value)
        left.unlink(missing_ok=True)


def train(executable, job, spec, project, folder):
    """Run Bolt on one job folder (the job itself, or the part of a static batch) up to the end or a pause."""
    from .training import job_progress, requested_total_epochs

    # Freeze the replacement waveform recipe in the folder Bolt actually reads.
    from nam.capture.project import atomic_write_json
    from .bolt_segment_esr import for_bolt
    from .workspace import read_json
    frozen = read_json(Path(folder) / "spec.json")
    translated = for_bolt(frozen)
    if translated is not frozen:
        atomic_write_json(Path(folder) / "spec.json", translated)
    problem = check(executable, folder, project)
    if problem:
        raise ValueError(f"Bolt cannot train this job: {problem}")
    epochs = requested_total_epochs(job, spec)
    options, where = _options(), []
    if spec.get("remote_engine") == "bolt":
        count = os.environ.get("PARANAM_BOLT_CLOUD_GPUS", "1")
        if count not in ("1", "2"):
            raise ValueError("Invalid Bolt cloud GPU count")
        where = ["--gpus", count]
    elif local_device(spec) == "cpu":
        where = ["--device", "cpu"]
        if threads := int(spec["preferences"].get("advanced_training", {}).get("fast_cpu_threads") or 0):
            options["env"]["BOLT_THREADS"] = str(threads)
    process = subprocess.Popen([str(executable), "train", str(folder), *where, "--epochs", str(epochs)], cwd=project,
                               stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, encoding="utf-8", errors="replace", **options)
    tied = _stop_with_parent(process)  # noqa: F841 - the handle must live as long as the training
    last = ""
    for line in process.stdout:
        print(line, end="", flush=True)
        last = line.strip() or last
    code = process.wait()
    finish_writing(folder)
    if code == NO_GRAPHICS_CARD:
        raise NoGraphicsCard("No graphics card of this computer can train" + (f" ({last})" if last else "")
                             + ". Choose the CPU device.")
    progress = job_progress(folder)
    state = progress.get("status")
    if code or state not in ("completed", "paused", "stopped"):
        raise RuntimeError(progress.get("error") or f"Bolt ended with code {code}, status {state}: {last}")
    return state


def static_part(job, spec, member):
    """The folder where Bolt trains one capture of a static batch: the same frozen job, with that capture only."""
    from .bolt_convert import member_template
    from .fast_cpu_training import save
    from .workspace import read_json

    folder = job / f"bolt-{member}"
    template = member_template(job, member)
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
    if part["model"]["net"]["config"].get("trainable_ir_taps"):
        modules = part["learning"].setdefault("bolt_modules", {})
        if modules.get("trainable_ir", {}) != {}:
            raise ValueError("Trainable IR takes its taps from the frozen model")
        modules["trainable_ir"] = {}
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


def ensemble_part(job, spec, member):
    """Freeze each independently initialized network as one Bolt job."""
    from .fast_cpu_training import save
    from .workspace import read_json

    folder = job / f"bolt-{member}"
    template_path = (job / "fast-cpu-template.json" if member == 0 else
                     job / f"member-{member}" / "native-template.json")
    if not template_path.is_file():
        raise ValueError(f"No frozen training template for ensemble member {member + 1}")
    part = copy.deepcopy(spec)
    part["members"] = 1
    part["preferences"]["mode"] = "normal"
    part["learning"]["seed"] = int(part["learning"].get("seed") or 0) + int(spec.get("round", 0)) * 101 + member
    save(folder / "spec.json", part)
    save(folder / "fast-cpu-template.json", read_json(template_path))
    return folder


def run_ensemble(executable, job, spec, project, progress_write):
    """Train and resume one independently frozen Bolt job per ensemble member.

    The parent retains queue progress, member results and the round capture
    proposal. Each child's optimizer state remains in its own folder.
    """
    from .training import (TrainingPaused, TrainingStopped, _propose_captures,
                           job_progress, requested_total_epochs)
    from .training_log import member_marker
    from .workspace import Workspace, read_json

    progress_write(members=spec["members"], batch_size=spec["preferences"]["batch_size"])
    for member in range(spec["members"]):
        progress = job_progress(job)
        completed = list(progress.get("completed_members", []))
        saved = read_json(job / f"resume-{member}.json", {})
        epoch = int(saved.get("completed_epoch") or 0)
        epochs = requested_total_epochs(job, spec)
        if member in completed and epoch >= epochs:
            continue
        if member in completed:
            completed.remove(member)
        action = read_json(job / "command.json", {}).get("action")
        if action in ("pause", "stop"):
            progress_write(status="paused" if action == "pause" else "stopped",
                           member=member, completed_epoch=epoch, eta=None)
            return
        folder = ensemble_part(job, spec, member)
        child_progress = job_progress(folder)
        print(member_marker(member), end="", flush=True)
        progress_write(status="running", member=member, completed_members=completed, epochs=epochs,
                       epoch=epoch, completed_epoch=epoch, batch_fraction=0, eta=None,
                       best_esr=child_progress.get("best_esr"), best_train_esr=None,
                       esr_history=child_progress.get("esr_history", []), esr_history_member=member)
        with mirrored(job, folder, member, progress_write):
            # The child has a normal one-member spec on disk. Parent epochs and
            # any pause command are still controlled by the parent queue.
            state = train(executable, job, spec, project, folder)
        if state != "completed":
            progress_write(status=state, eta=None, batch_fraction=0)
            return
        publish(job, spec, progress_write, member, folder)

    progress = job_progress(job)
    results, exports = progress.get("member_results", {}), progress.get("member_exports", {})
    candidates = [(results[key]["best_esr"], key) for key in exports
                  if results.get(key, {}).get("best_esr") is not None]
    if candidates:
        best_esr, member = min(candidates)
        progress = progress_write(export=exports[member], best_esr=best_esr)
    if spec.get("round", 0) + 1 < spec["preferences"].get("rounds", 1):
        try:
            additions = _propose_captures(Workspace(project), job, spec, progress)
        except (TrainingPaused, TrainingStopped) as error:
            progress_write(status="paused" if isinstance(error, TrainingPaused) else "stopped",
                           eta=None, message="Active learning capture proposal interrupted")
            return
        if additions:
            progress_write(status="needs_captures", completed_at=None, eta=0, additions=len(additions),
                           message=f"{len(additions)} new captures suggested")
            return
    progress_write(status="completed", completed_at=time.time(), eta=0, message="Bolt ensemble completed")


def finished_model(job, spec, member=0, folder=None, *, intermediate=False):
    """The best model so far, completed like those of the native engines."""
    from .a2_flavors import flavor_for
    from .export_metadata import finalize_native_export
    from .workspace import read_json

    static = bool(spec.get("static_captures"))
    ensemble = spec["preferences"].get("mode") == "active_learning"
    folder = folder or (Path(job) / f"bolt-{member}" if static or ensemble else Path(job))
    best = folder / "member-0" / ("model.nam" if static else "model_parametric.pnam")
    if not best.is_file():
        raise FileNotFoundError(best)
    model = read_json(best)
    training = model["metadata"].setdefault("training", {})
    training["backend"] = "Bolt"
    flavor = flavor_for(spec)
    if flavor != "packed":
        # The exporter expects the numbers of both widths, then drops those of the one that was not trained.
        other = "lite" if flavor == "full" else "full"
        for key in ("validation_esr_", "epoch_"):
            training.setdefault(key + other, training.get(key + flavor))
    if model["architecture"] == "WaveNet":  # a single static width
        child = copy.deepcopy(model)
        child["metadata"].pop("training", None)
        model = dict(version=model["version"], architecture="SlimmableContainer", metadata=model["metadata"],
                     sample_rate=model.get("sample_rate"), weights=[],
                     config=dict(submodels=[dict(max_value=1.0, model=child)]))
    return finalize_native_export(model, spec, member, intermediate=intermediate)


def answer_export_request(job, spec):
    """Save the best model so far while Bolt goes on training, if the user asked for it."""
    from .fast_cpu_training import save
    from .training import job_progress
    from .workspace import read_json

    request = read_json(job / "export-request.json", {})
    if not request or request["id"] == read_json(job / "export-result.json", {}).get("id"):
        return
    member = job_progress(job).get("member", 0)
    separate = spec.get("static_captures") or spec["preferences"].get("mode") == "active_learning"
    folder = job / f"bolt-{member}" if separate else job
    if not any((folder / "member-0").glob("model*.*nam")):
        return  # nothing to export before the first validation: answered as soon as there is
    try:
        save(Path(request["path"]), finished_model(job, spec, member, intermediate=True))
        result = dict(id=request["id"], ok=True, path=request["path"])
    except Exception as error:  # whatever it is, the user is waiting for an answer
        result = dict(id=request["id"], ok=False, error=str(error))
    save(job / "export-result.json", result)


@contextmanager
def answering_exports(job, spec):
    finished = threading.Event()

    def follow():
        while not finished.wait(.5):
            try:
                answer_export_request(job, spec)
            except (OSError, ValueError) as error:  # a file being replaced: try again on the next round
                print(f"Bolt export: {error}", flush=True)

    follower = threading.Thread(target=follow, daemon=True)
    follower.start()
    try:
        yield
    finally:
        finished.set()
        follower.join()


def publish(job, spec, progress_write, member=0, folder=None):
    """Export the best model like the native engines do: same name, folder, loudness, gain and provenance."""
    from .fast_cpu_training import save
    from .model_names import model_basename

    capture = spec["static_captures"][member] if spec.get("static_captures") else None
    progress = progress_write(message="Calculating export loudness and gain")
    model = finished_model(job, spec, member, folder)
    root = Path(spec.get("models_directory") or Path(spec["project"]) / "models" / job.name)
    target = root / (model_basename(model["metadata"].get("name") or "ParaNAM", "ParaNAM") + (".nam" if capture else ".pnam"))
    exports = dict(progress.get("member_exports", {}))
    ensemble = not capture and spec["preferences"].get("mode") == "active_learning"
    if ensemble:
        target = root / f"member-{member}" / target.name
    elif capture and any(path == str(target) for key, path in exports.items() if key != str(member)):
        target = root / capture["id"] / target.name  # two captures with the same name
    save(target, model)
    exports[str(member)] = str(target)
    results = dict(progress.get("member_results", {}))
    results[str(member)] = dict(completed_at=time.time(), completed_epoch=progress.get("completed_epoch"),
                                best_esr=progress.get("best_esr"), best_train_esr=progress.get("best_train_esr"),
                                esr_history=progress.get("esr_history", []))
    changes = dict(completed_members=sorted({*progress.get("completed_members", []), member}), member_results=results,
                   export=str(target), member_exports=exports, exports=[exports[key] for key in sorted(exports, key=int)])
    if not capture and not ensemble:
        changes.update(status="completed", completed_at=time.time(), eta=0, message="Bolt training completed")
    progress_write(**changes)

