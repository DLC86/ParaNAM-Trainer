"""One local worker and one independent worker per cloud provider."""

import copy
import os
from pathlib import Path
import sys

from filelock import FileLock, Timeout
from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, QThread, Signal

from nam.capture.project import atomic_write_json
from . import training
from .remote_training import REMOTE_DEVICES
from .training_queue import TrainingQueue, ACTIVE, FINISHED, process_alive
from .workspace import read_json


class PrepareTraining(QThread):
    ready = Signal(dict)
    failed = Signal(str)

    def __init__(self, queue, workspace, parent=None):
        super().__init__(parent)
        self.queue = queue
        self.workspace = copy.copy(workspace)
        self.workspace.project = workspace.project.model_copy(deep=True)
        self.workspace.preferences = copy.deepcopy(workspace.preferences)
        self.workspace.draft_controls = copy.deepcopy(workspace.draft_controls)

    def run(self):
        try:
            self.ready.emit(self.queue.add(self.workspace))
        except Exception as error:
            self.failed.emit(str(error))


class ExportSavedBest(QThread):
    def __init__(self, job, parent=None):
        super().__init__(parent)
        self.job = Path(job)

    def run(self):
        request = read_json(self.job / "export-request.json", {})
        try:
            path = training.export_saved_best(self.job, request["path"])
            result = dict(id=request["id"], ok=True, path=path)
        except Exception as error:
            result = dict(id=request.get("id"), ok=False, error=str(error))
        atomic_write_json(self.job / "export-result.json", result)


class QueueController(QObject):
    changed = Signal()
    failed = Signal(str)

    def __init__(self, directory, parent=None):
        super().__init__(parent)
        self.store = TrainingQueue(directory)
        self.guard = FileLock(str(self.store.directory / "runner.lock"))
        self.process = None
        self.active_id = None
        self.remote_processes = {"colab": None, "kaggle": None}
        self.remote_ids = {"colab": None, "kaggle": None}
        self.remote_guards = {
            provider: FileLock(str(self.store.directory / f"remote-{provider}-runner.lock"))
            for provider in self.remote_ids
        }
        self.enabled = False
        self.preparing = None
        self.control_path = self.store.directory / "queue-control.json"
        self.paused_queue_id = read_json(self.control_path, {}).get("paused_job")
        self.reconcile_interrupted()

    @staticmethod
    def _provider(device):
        return "kaggle" if device == "kaggle" else "colab"

    def is_active(self, identifier):
        return identifier is not None and (identifier == self.active_id or identifier in self.remote_ids.values())

    def reconcile_interrupted(self):
        from .recovery import RecoveryRequired

        for entry in self.store.entries():
            if entry["state"] in ACTIVE:
                if entry.get("device") in REMOTE_DEVICES:
                    if process_alive(entry):
                        self.remote_ids[self._provider(entry["device"])] = entry["id"]
                    else:
                        progress = training.job_progress(entry["job"])
                        state = progress.get("status")
                        try:
                            self.store.update(
                                entry["id"], pid=None, pid_started=None,
                                state=state if state in FINISHED | {"awaiting_colab"} else "queued",
                                reconnect=state not in FINISHED | {"awaiting_colab"},
                            )
                        except RecoveryRequired:
                            pass
                    continue
                if process_alive(entry):
                    self.active_id = entry["id"]
                else:
                    progress = training.job_progress(entry["job"])
                    state = progress.get("status")
                    try:
                        self.store.update(
                            entry["id"],
                            state=state if state in FINISHED else "interrupted",
                            pid=None,
                        )
                    except RecoveryRequired:
                        pass  # Read-only recovery must still allow the UI to open.

    def enqueue(self, workspace):
        if self.preparing:
            raise ValueError("Wait for the current training copy to finish.")
        self.preparing = PrepareTraining(self.store, workspace, self)
        self.preparing.ready.connect(lambda entry: self.changed.emit())
        self.preparing.failed.connect(self.failed.emit)
        self.preparing.finished.connect(self._prepared)
        self.preparing.start()

    def _prepared(self):
        self.preparing.deleteLater()
        self.preparing = None
        self.changed.emit()
        self.tick()

    def start(self, *, resume_paused=True):
        from .recovery import require_resolved

        require_resolved(self.store.path)
        if self.paused_queue_id:
            entry = self.store.get(self.paused_queue_id)
            if resume_paused and entry and entry["state"] in ("paused", "interrupted", "failed"):
                self.store.prepare_resume(entry["id"])
                self.store.prioritize(entry["id"])
            self.paused_queue_id = None
            atomic_write_json(self.control_path, {})
        self.enabled = True
        self.tick()

    def pause_queue(self):
        # Disable scheduling before issuing the pause: the worker can exit and
        # emit changed/finished immediately, and must never launch its successor.
        self.enabled = False
        self.paused_queue_id = self.active_id
        atomic_write_json(self.control_path, {"paused_job": self.paused_queue_id})
        if self.active_id:
            self.pause(self.active_id)
        self.changed.emit()

    def tick(self):
        self._tick_remote()
        if self.active_id:
            entry = self.store.get(self.active_id)
            progress = training.job_progress(entry["job"])
            if self.process is None and not process_alive(entry):
                self._finish(0)
            elif progress.get("status") in FINISHED and self.process is None:
                self._finish(0)
            return
        if not self.enabled:
            return
        entries = [e for e in self.store.entries() if e["state"] == "queued"]
        entry = next((e for e in entries if e.get("device") not in REMOTE_DEVICES), None)
        if not entry:
            self.enabled = self.preparing is not None or bool(entries) or any(self.remote_ids.values())
            return
        try:
            self.guard.acquire(timeout=0)
        except Timeout:
            return
        self.active_id = entry["id"]
        try:
            self.store.update(entry["id"], state="starting")
        except StopIteration:
            self.active_id = None
            self.guard.release()
            return  # Another app window removed this waiting instance.
        job = Path(entry["job"])
        spec = read_json(job / "spec.json", {}, tolerate_corrupt=True)
        from .recovery import is_blocked

        recovery_blocked = (
            is_blocked(job / "spec.json")
            or is_blocked(job / "progress.json")
            or training.job_progress(job).get("recovery_required")
        )
        if not spec or not Path(spec.get("project", "")).is_dir() or recovery_blocked:
            self.store.update(
                entry["id"],
                state="failed",
                error=(
                    "This instance needs state recovery. Use Review recovery before resuming."
                    if recovery_blocked
                    else "Training files are unavailable. Reconnect this project's drive, then Resume."
                ),
            )
            self.active_id = None
            self.guard.release()
            self.changed.emit()
            return
        process = QProcess(self)
        process.setWorkingDirectory(spec["project"])
        process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        environment = QProcessEnvironment.systemEnvironment()
        if not getattr(sys, "frozen", False):
            environment.insert(
                "PYTHONPATH",
                str(Path(__file__).resolve().parent.parent)
                + os.pathsep
                + environment.value("PYTHONPATH"),
            )
        process.setProcessEnvironment(environment)
        process.readyReadStandardOutput.connect(lambda: process.readAllStandardOutput())
        process.started.connect(self._started)
        process.finished.connect(self._finish)
        process.errorOccurred.connect(self._error)
        self.process = process
        args = ["--train-worker", str(job)]
        from . import gpu_runtime

        if spec["preferences"]["device"] == "auto" and gpu_runtime.ready():
            args.append("--gpu-runtime")
        if not getattr(sys, "frozen", False):
            args = ["-m", "paranam"] + args
        process.start(sys.executable, args)
        self.changed.emit()

    def _tick_remote(self):
        for provider in self.remote_ids:
            self._tick_provider(provider)

    def _tick_provider(self, provider):
        identifier = self.remote_ids[provider]
        if identifier:
            if self.remote_processes[provider] is None:
                entry = self.store.get(identifier)
                if not entry or not process_alive(entry):
                    self._finish_remote(provider, 0)
            return
        entry = next((e for e in self.store.entries()
                      if e["state"] == "queued" and e.get("device") in REMOTE_DEVICES
                      and self._provider(e["device"]) == provider
                      and (self.enabled or e.get("reconnect"))), None)
        if entry is None:
            return
        try:
            self.remote_guards[provider].acquire(timeout=0)
        except Timeout:
            return
        identifier = entry["id"]
        try:
            self.store.update(identifier, state="starting", reconnect=False)
        except StopIteration:
            self.remote_guards[provider].release()
            return
        process = QProcess(self)
        self.remote_processes[provider] = process
        self.remote_ids[provider] = identifier
        process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        environment = QProcessEnvironment.systemEnvironment()
        if not getattr(sys, "frozen", False):
            root = str(Path(__file__).resolve().parents[1])
            environment.insert("PYTHONPATH", root + os.pathsep + environment.value("PYTHONPATH"))
        process.setProcessEnvironment(environment)
        process.started.connect(lambda: self._started_remote(provider, identifier))
        process.readyReadStandardOutput.connect(lambda: process.readAllStandardOutput())
        process.finished.connect(lambda code, *_: self._finish_remote(provider, code, identifier))
        process.errorOccurred.connect(
            lambda error: self._finish_remote(provider, 1, identifier)
            if error == QProcess.ProcessError.FailedToStart else None)
        args = ["--remote-training", entry["device"], entry["job"]]
        if not getattr(sys, "frozen", False):
            args[:0] = ["-m", "paranam"]
        process.start(sys.executable, args)
        self.changed.emit()

    def _started_remote(self, provider, identifier):
        import psutil

        if self.remote_ids[provider] != identifier:
            return
        try:
            process = psutil.Process(self.remote_processes[provider].processId())
        except psutil.NoSuchProcess:
            return
        self.store.update(identifier, state="running", pid=process.pid,
                          pid_started=process.create_time())
        self.changed.emit()

    def _finish_remote(self, provider, code, identifier=None):
        current = self.remote_ids[provider]
        if not current or (identifier is not None and identifier != current):
            return
        entry = self.store.get(current)
        if entry:
            progress = training.job_progress(entry["job"])
            state = progress.get("status")
            if state not in FINISHED | {"awaiting_colab"}:
                state = "failed" if code else "interrupted"
                progress.update(status=state, message="Remote connection interrupted. Use Retry to reconnect.")
                try:
                    atomic_write_json(Path(entry["job"]) / "progress.json", progress)
                except OSError:
                    pass
            self.store.update(current, state=state, pid=None, pid_started=None)
        self.remote_ids[provider] = None
        process = self.remote_processes[provider]
        if process:
            process.deleteLater()
            self.remote_processes[provider] = None
        guard = self.remote_guards[provider]
        if guard.is_locked:
            guard.release()
        self.changed.emit()

    def detach_remote(self):
        """Close the local connection. The notebook continues on the provider."""
        for provider, process in self.remote_processes.items():
            if process:
                process.blockSignals(True)
                process.kill()
                process.waitForFinished(1000)
                process.deleteLater()
                self.remote_processes[provider] = None
            guard = self.remote_guards[provider]
            if guard.is_locked:
                guard.release()

    def _started(self):
        import psutil

        try:
            process = psutil.Process(self.process.processId())
        except psutil.NoSuchProcess:
            return  # A very short-lived worker will be handled by finished/error.
        self.store.update(
            self.active_id,
            state="running",
            pid=process.pid,
            pid_started=process.create_time(),
        )
        self.changed.emit()

    def _error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            if self.active_id:
                self.store.update(self.active_id, error=self.process.errorString())
            self._finish(1)

    def _finish(self, code=0, *_):
        if not self.active_id:
            return
        entry = self.store.get(self.active_id)
        progress = training.job_progress(entry["job"])
        state = progress.get("status")
        if state not in FINISHED:
            state = "failed" if code else "interrupted"
            progress.update(
                status=state,
                message=entry.get("error")
                or "Worker interrupted; resume restarts the last incomplete epoch.",
            )
            try:
                atomic_write_json(Path(entry["job"]) / "progress.json", progress)
            except OSError:
                pass  # A disconnected project drive must not block other projects.
        self.store.update(self.active_id, state=state, pid=None, pid_started=None)
        self.active_id = None
        if self.process:
            self.process.deleteLater()
            self.process = None
        self.guard.release()
        self.changed.emit()

    def pause(self, identifier):
        entry = self.store.get(identifier)
        if not entry:
            return
        if entry.get("device") in REMOTE_DEVICES and entry["state"] != "queued":
            if entry.get("device") != "colab_auto" or entry["state"] not in ACTIVE - {"pausing", "stopping"}:
                return
        training.command(entry["job"], "pause")
        if identifier == self.active_id or entry["state"] in ACTIVE:
            self.store.update(identifier, state="pausing")
        elif entry["state"] == "queued":
            self.store.update(identifier, state="paused")
        self.changed.emit()

    def stop(self, identifier):
        entry = self.store.get(identifier)
        if not entry:
            return
        if entry.get("device") == "kaggle" and entry["state"] in ACTIVE:
            state = read_json(Path(entry["job"]) / "remote.json", {})
            if state.get("kernel_requested") or state.get("submitted"):
                raise ValueError("Cancel this version in Kaggle; ParaNAM will detect the cancellation.")
            training.command(entry["job"], "stop")
            self.store.update(identifier, state="stopping")
            self.changed.emit()
            return
        if entry.get("device") == "colab_auto" and entry["state"] in ACTIVE:
            training.command(entry["job"], "stop")
            self.store.update(identifier, state="stopping")
            self.changed.emit()
            return
        if entry.get("device") in REMOTE_DEVICES and entry["state"] in ACTIVE | {"awaiting_colab"}:
            raise ValueError("Use the provider's notebook to stop the remote run.")
        training.command(entry["job"], "stop")
        if identifier == self.active_id or entry["state"] in ACTIVE:
            self.store.update(identifier, state="stopping")
        else:
            self.store.update(identifier, state="stopped")
        self.changed.emit()
