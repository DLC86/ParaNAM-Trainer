"""Independent local CPU/GPU workers and one worker per cloud provider."""

import copy
import os
from pathlib import Path
import sys

from filelock import FileLock, Timeout
from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, QThread, Signal, Slot

from nam.capture.project import atomic_write_json
from . import training
from .remote_training import REMOTE_DEVICES
from .fast_cpu_options import VULKAN_TRAINING_DEVICES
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
        self.local_ids = {"cpu": None, "gpu": None}
        self.local_processes = {"cpu": None, "gpu": None}
        self.local_guards = {
            "cpu": FileLock(str(self.store.directory / "runner.lock")),
            "gpu": FileLock(str(self.store.directory / "gpu-runner.lock")),
        }
        self.remote_processes = {"colab": None, "kaggle": None}
        self.remote_ids = {"colab": None, "kaggle": None}
        self.remote_guards = {
            provider: FileLock(str(self.store.directory / f"remote-{provider}-runner.lock"))
            for provider in self.remote_ids
        }
        self.enabled = False
        self.preparing = None
        self.control_path = self.store.directory / "queue-control.json"
        control = read_json(self.control_path, {})
        self.paused_queue_ids = list(control.get("paused_jobs") or
                                     ([control["paused_job"]] if control.get("paused_job") else []))
        self.reconcile_interrupted()

    @staticmethod
    def _provider(device):
        return "kaggle" if device == "kaggle" else "colab"

    @property
    def active_id(self):
        # The primary local job is retained for existing UI/navigation clients.
        return next((identifier for identifier in self.local_ids.values() if identifier), None)

    @active_id.setter
    def active_id(self, identifier):
        # Compatibility with legacy clients that tracked one local job.
        self.local_ids["cpu"] = identifier

    @property
    def process(self):
        return self.process_for(self.active_id)

    @property
    def paused_queue_id(self):
        return self.paused_queue_ids[0] if self.paused_queue_ids else None

    def process_for(self, identifier):
        return next((self.local_processes[slot] for slot, active in self.local_ids.items()
                     if identifier is not None and active == identifier), None)

    def is_local_active(self, identifier):
        return identifier is not None and identifier in self.local_ids.values()

    def is_active(self, identifier):
        return self.is_local_active(identifier) or (
            identifier is not None and identifier in self.remote_ids.values())

    @staticmethod
    def _auto_has_gpu():
        from .fast_cpu_options import _automatic_gpu_name
        try:
            return bool(_automatic_gpu_name())
        except (RuntimeError, OSError):
            return False

    @staticmethod
    def _auto_can_try_vulkan(entry):
        from .fast_cpu_options import resolve_automatic_device
        from .workspace import read_json
        if entry.get("device") != "auto":
            return False
        spec = read_json(Path(entry["job"]) / "spec.json", {}, tolerate_corrupt=True) if entry.get("job") else {}
        return (entry.get("device") == "auto"
                and not entry.get("automatic_vulkan_unavailable")
                and not entry.get("automatic_gpu_unavailable")
                and resolve_automatic_device(spec.get("preferences")) == "gpu")

    def _local_slot(self, entry):
        from .fast_cpu_options import canonical_device
        device = entry.get("device", "auto")
        if device != "auto":
            try:
                device, _ = canonical_device(device)
            except ValueError:
                device = "cpu"
        if device == "cpu":
            return "cpu"
        if device == "gpu":
            return "gpu"
        from .fast_cpu_options import resolve_automatic_device
        from .workspace import read_json
        if entry.get("automatic_gpu_unavailable") or entry.get("automatic_vulkan_unavailable"):
            return "cpu"
        spec = read_json(Path(entry["job"]) / "spec.json", {}, tolerate_corrupt=True) if entry.get("job") else {}
        return resolve_automatic_device(spec.get("preferences"))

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
                    slot = entry.get("local_slot") or self._local_slot(entry)
                    self.local_ids[slot] = entry["id"]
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
        if self.paused_queue_ids:
            if resume_paused:
                for identifier in reversed(self.paused_queue_ids):
                    entry = self.store.get(identifier)
                    if entry and entry["state"] in ("paused", "interrupted", "failed"):
                        self.store.prepare_resume(identifier)
                        self.store.prioritize(identifier)
            self.paused_queue_ids = []
            atomic_write_json(self.control_path, {})
        self.enabled = True
        self.tick()

    def pause_queue(self):
        # Disable scheduling before issuing the pause: the worker can exit and
        # emit changed/finished immediately, and must never launch its successor.
        self.enabled = False
        self.paused_queue_ids = [identifier for identifier in self.local_ids.values() if identifier]
        atomic_write_json(self.control_path, {"paused_jobs": self.paused_queue_ids})
        for identifier in self.paused_queue_ids:
            self.pause(identifier)
        self.changed.emit()

    def tick(self):
        if getattr(self, "_ticking", False):
            return
        self._ticking = True
        try:
            self._tick()
        finally:
            self._ticking = False

    def _tick(self):
        if getattr(self, "hardware_benchmark_active", False):
            return  # no training may overlap the explicit hardware benchmark
        # Recover an interrupted controller after a durable switch pause.
        for entry in self.store.entries():
            if entry.get("switch_device") and entry["state"] in FINISHED and not self.is_active(entry["id"]):
                self._complete_device_switch(entry["id"])
        self._tick_remote()
        for slot, identifier in tuple(self.local_ids.items()):
            if identifier and self.local_processes[slot] is None:
                entry = self.store.get(identifier)
                if not entry or not process_alive(entry):
                    self._finish_local(slot, 0, identifier)
        if not self.enabled:
            return
        entries = [e for e in self.store.entries() if e["state"] == "queued"
                   and e.get("device") not in REMOTE_DEVICES
                   and not self.is_active(e["id"])]
        for entry in entries:
            if not self.enabled:
                break
            slot = self._local_slot(entry)
            if self.local_ids[slot] is None:
                self._start_local(slot, entry)
        if not any(self.local_ids.values()):
            self.enabled = (self.preparing is not None
                            or any(e["state"] == "queued" for e in self.store.entries())
                            or any(self.remote_ids.values()))

    def _start_local(self, slot, entry):
        guard = self.local_guards[slot]
        try:
            guard.acquire(timeout=0)
        except Timeout:
            return
        identifier = entry["id"]
        if slot == "gpu" and self._auto_can_try_vulkan(entry):
            try:
                from .device_transfer import automatic_vulkan_fallback
                entry = automatic_vulkan_fallback(self.store, entry)
            except Exception as error:
                guard.release()
                self.store.update(identifier, state="failed", error=str(error))
                self.changed.emit()
                return
            if entry.get("device") == "auto" and not self._auto_has_gpu():
                # No compatible GPU: let the next tick acquire the CPU slot.
                guard.release()
                return
        if slot == "cpu" and entry.get("device") == "auto":
            try:
                from .device_transfer import automatic_cpu_fallback
                entry = automatic_cpu_fallback(self.store, entry)
            except Exception as error:
                guard.release()
                self.store.update(identifier, state="failed", error=str(error))
                self.changed.emit()
                return
        self.local_ids[slot] = identifier
        try:
            self.store.update(identifier, state="starting", local_slot=slot)
        except StopIteration:
            self.local_ids[slot] = None
            guard.release()
            return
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
                identifier,
                state="failed",
                error=(
                    "This instance needs state recovery. Use Review recovery before resuming."
                    if recovery_blocked
                    else "Training files are unavailable. Reconnect this project's drive, then Resume."
                ),
            )
            self.local_ids[slot] = None
            guard.release()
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
                + os.pathsep + environment.value("PYTHONPATH"),
            )
        # Never let an Automatic worker silently occupy the other resource slot.
        environment.remove("PARANAM_FORCE_CPU")
        if slot == "cpu" and spec["preferences"]["device"] == "auto":
            environment.insert("PARANAM_FORCE_CPU", "1")
        process.setProcessEnvironment(environment)
        self.local_processes[slot] = process
        # Bound QObject slots have a receiver lifetime. Avoid Python closures
        # capturing the process/controller across deferred QObject deletion.
        process.readyReadStandardOutput.connect(self._local_output_signal)
        process.started.connect(self._local_started_signal)
        process.finished.connect(self._local_finished_signal)
        process.errorOccurred.connect(self._local_error_signal)
        args = ["--train-worker", str(job)]
        if entry.get("automatic_vulkan_selected"):
            args.append("--automatic-vulkan")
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
                      and not self.is_active(e["id"])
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
        self._complete_device_switch(current)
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

    def _local_sender_slot(self):
        sender = self.sender()
        return next((slot for slot, process in self.local_processes.items()
                     if process is not None and process is sender), None)

    @Slot()
    def _local_output_signal(self):
        slot = self._local_sender_slot()
        if slot is not None:
            self.local_processes[slot].readAllStandardOutput()

    @Slot()
    def _local_started_signal(self):
        slot = self._local_sender_slot()
        if slot is not None:
            self._started_local(slot, self.local_ids[slot])

    @Slot(int, QProcess.ExitStatus)
    def _local_finished_signal(self, code, exit_status):
        slot = self._local_sender_slot()
        if slot is not None:
            self._finish_local(slot, code or int(exit_status == QProcess.ExitStatus.CrashExit),
                               self.local_ids[slot])

    @Slot(QProcess.ProcessError)
    def _local_error_signal(self, error):
        slot = self._local_sender_slot()
        if slot is not None:
            self._error_local(slot, error, self.local_ids[slot])

    def _started_local(self, slot, identifier):
        import psutil

        if self.local_ids[slot] != identifier:
            return
        try:
            process = psutil.Process(self.local_processes[slot].processId())
        except psutil.NoSuchProcess:
            return
        self.store.update(identifier, state="running", pid=process.pid,
                          pid_started=process.create_time())
        self.changed.emit()

    def _error_local(self, slot, error, identifier):
        if error == QProcess.ProcessError.FailedToStart and self.local_ids[slot] == identifier:
            self.store.update(identifier, error=self.local_processes[slot].errorString())
            self._finish_local(slot, 1, identifier)

    def _finish_local(self, slot, code=0, identifier=None):
        current = self.local_ids[slot]
        if not current or (identifier is not None and identifier != current):
            return
        entry = self.store.get(current)
        retry_vulkan = False
        if entry:
            progress = training.job_progress(entry["job"])
            state = progress.get("status")
            if (slot == "gpu" and code == 76 and entry.get("automatic_vulkan_selected")
                    and entry.get("device") in ("gpu", "vulkan") and not entry.get("switch_device")):
                retry_vulkan = True
                state = ("stopped" if entry["state"] == "stopping" else
                         "paused" if entry["state"] == "pausing" or not self.enabled else "queued")
                progress.update(status=state, message="GPU unavailable; Automatic will use CPU")
                atomic_write_json(Path(entry["job"]) / "progress.json", progress)
            elif (slot == "gpu" and code == 75 and entry.get("device") == "auto"
                    and entry["state"] not in ("pausing", "stopping")
                    and not entry.get("switch_device")):
                # The worker exits before entering the training loop when its
                # startup GPU probe fails. Release the GPU slot before scheduling
                # its CPU fallback. Never occupy both slots with one instance.
                state = "queued" if self.enabled else "paused"
                progress.update(status=state, message="GPU unavailable; using CPU fallback")
                atomic_write_json(Path(entry["job"]) / "progress.json", progress)
                self.store.update(current, automatic_gpu_unavailable=True)
            elif state not in FINISHED:
                state = "failed" if code else "interrupted"
                progress.update(
                    status=state,
                    message=entry.get("error")
                    or "Worker interrupted; resume restarts the last incomplete epoch.",
                )
                try:
                    atomic_write_json(Path(entry["job"]) / "progress.json", progress)
                except OSError:
                    pass
            # A member-level pause releases the worker, not the whole batch.
            from . import member_control
            job = Path(entry["job"])
            spec = read_json(job / "spec.json", {})
            if (not code and state in ("paused", "stopped") and self.enabled
                    and spec.get("static_captures") and (job / "member-control.json").exists()
                    and not read_json(job / "command.json", {}).get("action")
                    and not entry.get("switch_device")
                    and any(str(i) not in member_control.holds(job)
                            for i in member_control.pending(job, spec, progress))):
                state = "queued"
                progress.update(status=state, message="Continuing remaining static batch members")
                atomic_write_json(job / "progress.json", progress)
            self.store.update(current, state=state, pid=None, pid_started=None)
        self.local_ids[slot] = None
        process = self.local_processes[slot]
        self.local_processes[slot] = None
        if process is not None:
            process.blockSignals(True)
            process.deleteLater()
        guard = self.local_guards[slot]
        if guard.is_locked:
            guard.release()
        if retry_vulkan:
            try:
                self.store.switch_device(current, "cpu")
                self.store.update(current, automatic_vulkan_unavailable=True,
                                  automatic_vulkan_selected=False)
                progress = training.job_progress(entry["job"])
                progress["message"] = "GPU unavailable; Automatic resolved to CPU"
                atomic_write_json(Path(entry["job"]) / "progress.json", progress)
            except Exception as error:
                # A conversion which cannot preserve a checkpoint must never
                # silently restart training or delete the original state.
                self.store.update(current, state="failed", error=str(error))
                progress = training.job_progress(entry["job"])
                progress.update(status="failed", message=str(error))
                atomic_write_json(Path(entry["job"]) / "progress.json", progress)
        self._complete_device_switch(current)
        self.changed.emit()

    def switch_device(self, identifier, device, *, colab_accelerator=None, kaggle_username=None):
        from .device_transfer import validate_switch, _canonical_target
        device = _canonical_target(device)
        entry = self.store.get(identifier)
        validate_switch(entry, device)
        if self.is_active(identifier):
            already_exiting = entry["state"] in ("pausing", "stopping")
            self.store.update(identifier, switch_device=device,
                              switch_colab_accelerator=colab_accelerator,
                              switch_kaggle_username=kaggle_username,
                              state=entry["state"] if already_exiting else "pausing")
            # Do not undo a Stop or an already-issued Pause. The desired
            # device is applied only once that worker has exited.
            if not already_exiting:
                from . import bolt_training
                from .workspace import read_json as read
                spec = read(Path(entry["job"]) / "spec.json", {})
                # Bolt knows only pause and stop. The device changes once it has saved its state and left.
                training.command(entry["job"], "pause" if bolt_training.trains(entry["job"], spec) else "switch_device")
        elif entry["state"] in ACTIVE:
            raise ValueError("Wait for the current worker to exit.")
        else:
            self.store.switch_device(identifier, device, colab_accelerator=colab_accelerator,
                                     kaggle_username=kaggle_username)
        self.changed.emit()
        self.tick()

    def _complete_device_switch(self, identifier):
        entry = self.store.get(identifier)
        if not entry or not entry.get("switch_device"):
            return
        if entry["state"] not in FINISHED:
            return
        try:
            self.store.switch_device(identifier, entry["switch_device"],
                                     resume=self.enabled,
                                     colab_accelerator=entry.get("switch_colab_accelerator"),
                                     kaggle_username=entry.get("switch_kaggle_username"))
        except Exception as error:
            self.store.update(identifier, switch_device=None, switch_colab_accelerator=None,
                              error=str(error))
            self.failed.emit(str(error))

    def control_members(self, identifier, members, action):
        """Control selected members without changing the others' requests."""
        from . import member_control
        entry = self.store.get(identifier)
        if not entry or entry.get("device") in REMOTE_DEVICES:
            raise ValueError("Individual training controls require a local static batch.")
        job = Path(entry["job"])
        spec = read_json(job / "spec.json", {})
        captures = spec.get("static_captures") or []
        if len(captures) < 2:
            raise ValueError("Select a static batch member.")
        progress = training.job_progress(job)
        pending = set(member_control.pending(job, spec, progress))
        selected = pending if members is None else pending.intersection(members)
        if not selected:
            return
        values = member_control.holds(job)
        global_action = read_json(job / "command.json", {}).get("action")
        if action == "resume":
            if entry["state"] in ("pausing", "stopping"):
                raise ValueError("Wait until the batch reaches its checkpoint.")
            if self.is_local_active(identifier):
                if global_action:
                    raise ValueError("Wait until the batch reaches its checkpoint.")
                for i in selected:
                    values.pop(str(i), None)
                member_control.write_holds(job, values)
                self.changed.emit()
                return
            # A globally paused batch must not restart its other members.
            if entry["state"] in ("paused", "stopped") and global_action in ("pause", "stop"):
                for i in pending:
                    values[str(i)] = "paused" if global_action == "pause" else "stopped"
            if entry["state"] != "queued":
                self.store.prepare_resume(identifier)
            for i in selected:
                values.pop(str(i), None)
            member_control.write_holds(job, values)
            self.start(resume_paused=False)
        else:
            for i in selected:
                values[str(i)] = "paused" if action == "pause" else "stopped"
            member_control.write_holds(job, values)
            if not self.is_active(identifier) and entry["state"] == "queued" and all(str(i) in values for i in pending):
                state = member_control.terminal_status(job, pending)
                progress.update(status=state)
                atomic_write_json(job / "progress.json", progress)
                self.store.update(identifier, state=state)
        self.changed.emit()

    def pause(self, identifier):
        entry = self.store.get(identifier)
        if not entry:
            return
        if entry.get("device") in REMOTE_DEVICES and entry["state"] != "queued":
            cooperative = entry.get("device") == "colab_auto" or (entry.get("device") == "kaggle" and read_json(Path(entry["job"]) / "remote.json", {}).get("interactive"))
            if not cooperative or entry["state"] not in ACTIVE - {"pausing", "stopping"}:
                return
        if entry.get("switch_device"):
            self.store.update(identifier, switch_device=None, switch_colab_accelerator=None)
        training.command(entry["job"], "pause")
        if self.is_local_active(identifier) or entry["state"] in ACTIVE:
            self.store.update(identifier, state="pausing")
        elif entry["state"] == "queued":
            self.store.update(identifier, state="paused")
        self.changed.emit()

    def stop(self, identifier):
        entry = self.store.get(identifier)
        if not entry:
            return
        if entry.get("switch_device"):
            self.store.update(identifier, switch_device=None, switch_colab_accelerator=None)
        if entry.get("device") == "kaggle" and entry["state"] in ACTIVE:
            state = read_json(Path(entry["job"]) / "remote.json", {})
            if not state.get("interactive") and (state.get("kernel_requested") or state.get("submitted")):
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
        if self.is_local_active(identifier) or entry["state"] in ACTIVE:
            self.store.update(identifier, state="stopping")
        else:
            self.store.update(identifier, state="stopped")
        self.changed.emit()
