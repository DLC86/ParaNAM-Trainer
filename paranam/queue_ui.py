"""Queue actions deliberately operate on instances, not the open project."""

from pathlib import Path
import time

from PySide6.QtCore import QItemSelectionModel, Qt, QUrl
from PySide6.QtGui import QDesktopServices, QColor
from PySide6.QtWidgets import QFileDialog, QTableWidgetItem, QInputDialog, QMenu, QMessageBox

from . import training
from .remote_training import COLAB_URL, REMOTE_DEVICES, device_label, preferred_device
from .training_queue import ACTIVE, FINISHED
from .workspace import Workspace, read_json


class QueueActions:
    @staticmethod
    def _queue_state_color(state):
        return QColor({
            "running": "#00ff00",
            "completed": "#00ffff",
            "paused": "#92979d",
            "stopped": "#ffa500",
            "failed": "#ff0000",
            "queued": "#f0f0f0",
            "pending": "#f0f0f0",
        }.get(state, "#f0f0f0"))

    @staticmethod
    def _queue_item_key(item):
        identifier = item.data(Qt.ItemDataRole.UserRole) if item else None
        if identifier is None:
            return None
        return identifier, item.data(Qt.ItemDataRole.UserRole + 1)

    def _selected_queue_rows(self):
        table = self.queue_table
        return tuple(
            key for index in sorted(table.selectionModel().selectedRows(), key=lambda index: index.row())
            if (key := self._queue_item_key(table.item(index.row(), 0))) is not None
        )

    def _selected_queue_ids(self):
        # A batch is one actionable queue entry even when several of its
        # member rows are selected. Keep queue order and never act twice.
        return tuple(dict.fromkeys(identifier for identifier, _ in self._selected_queue_rows()))

    def _selected_static_member(self):
        key = getattr(self, "_queue_selected_row", None)
        return key[1] if key and key[0] == self.selected_job_id else None

    def _queue_hide_details(self, spec=None):
        if len(self._selected_queue_rows()) > 1:
            return True
        if self._selected_static_member() is not None or not self.job:
            return False
        if spec is None:
            spec = self._cached_job_json(self.job, "spec.json")
        return len(spec.get("static_captures") or []) > 1

    def _queue_action_entries(self, entries=None):
        selected = self._selected_queue_ids()
        identifiers = selected if len(selected) > 1 else (self.selected_job_id,)
        if entries is None:
            entries = self.queue_controller.store.entries()
        by_id = {entry["id"]: entry for entry in entries}
        return [by_id[identifier] for identifier in identifiers if identifier in by_id]

    def _can_pause_queue_entry(self, entry):
        return entry["state"] == "queued" or (
            (self.queue_controller.is_local_active(entry["id"]) or
             ((entry.get("device") == "colab_auto" or (entry.get("device") == "kaggle" and self._cached_job_json(entry["job"], "remote.json").get("interactive"))) and self.queue_controller.is_active(entry["id"])))
            and entry["state"] not in ("pausing", "stopping")
        )

    def _can_resume_queue_entry(self, entry, *, multiple=False):
        from .recovery import is_blocked

        state = entry["state"]
        from .member_control import holds
        if entry.get("device") not in REMOTE_DEVICES and state in ("running", "queued", "starting") and holds(entry["job"]):
            return True
        if entry.get("device") in REMOTE_DEVICES and state == "completed":
            pending = self._cached_job_json(entry["job"], "spec.json")
            interactive = entry.get("device") == "kaggle" and self._cached_job_json(entry["job"], "remote.json").get("completed_checkpoint_downloaded") and self._cached_job_json(entry["job"], "remote.json").get("interactive")
            if not (pending.get("transfer_local_state") or pending.get("restore_colab_checkpoint") or interactive):
                return False
        if (
            state not in FINISHED - {"needs_captures"}
            or (multiple and state == "completed")
            or self.queue_controller.is_active(entry["id"])
            or getattr(self, "export_worker", None) is not None
        ):
            return False
        job = Path(entry["job"])
        if is_blocked(job / "spec.json") or is_blocked(job / "progress.json"):
            return False
        progress = training.job_progress(job)
        if progress.get("recovery_required"):
            return False
        if state != "completed":
            return True
        spec = self._cached_job_json(job, "spec.json")
        return bool(spec) and int(spec["preferences"]["epochs"]) > self._queue_epoch_floor(
            entry, spec, progress, include_started=False
        )

    @staticmethod
    def _queue_epoch_floor(entry, spec, progress, *, include_started=True):
        job = Path(entry["job"])
        completed = int(progress.get("completed_epoch") or 0)
        for member in range(int(spec.get("members", 1))):
            done = read_json(job / f"resume-{member}.json", {})
            completed = max(completed, int(done.get("completed_epoch") or 0))
        if include_started and entry["state"] in ACTIVE | {"completed"}:
            completed = max(completed, int(progress.get("epoch") or 0))
        return completed

    def start_training(self, *, allow_partial=False):
        if not self.workspace or self.busy():
            return
        if allow_partial:
            from .recovery import is_blocked

            # Never bypass a blocked queue, busy preparation or static training.
            if (self.pages.currentIndex() != 3 or self.train_button.isEnabled()
                    or self.queue_controller.preparing
                    or self.workspace.project.capture_type != "parametric"
                    or is_blocked(self.queue_controller.store.path)):
                return
        try:
            self.save_preferences()
            if self.workspace.plan_changed():
                raise ValueError(
                    "Apply the modified controls/plan before adding training."
                )
            partial = not self.workspace.training_ready()
            if partial:
                if not allow_partial:
                    raise ValueError("Complete every planned capture first.")
                # Validate before showing cloud account/compute consent dialogs.
                self.workspace._partial_training_workspace()
            elif allow_partial:
                return
            if self.workspace.preferences["device"] == "kaggle":
                username = self.kaggle_account()
                if not username:
                    username = self.configure_kaggle_account()
                    if not username:
                        return
                self.workspace.preferences["kaggle_username"] = username
            if self.workspace.preferences["device"] == "colab_auto":
                from .cloud_accounts import colab_signed_in

                if not colab_signed_in() and not self.configure_colab_account():
                    return
                accelerator = self.settings.value("colab_accelerator", "T4", type=str)
                if QMessageBox.question(
                    self, "Google Colab",
                    f"Run on Colab ({accelerator})? Google may charge compute units. "
                    "Your captures will be uploaded to a remote runtime, which ParaNAM "
                    "will attempt to release when training finishes or you stop the job. "
                    "Free GPU access is not guaranteed.",
                ) != QMessageBox.StandardButton.Yes:
                    return
                self.workspace.preferences["colab_accelerator"] = accelerator
            self.metadata_editor.emit_metadata()
            # Freeze only the completed subset, after current metadata and
            # cloud preferences have been saved. The live project stays intact.
            queued_workspace = (self.workspace._partial_training_workspace()
                                if partial else self.workspace)
            self.queue_controller.enqueue(queued_workspace)
            author = self.workspace.project.user_metadata.get("modeled_by")
            if author:
                self.settings.setValue("last_model_author", author)
            self.queue_controller.preparing.ready.connect(self._new_queue_entry)
            self.navigate(4)
            self.training_status.setText("Preparing an independent training instance…")
            self.update_enabled()
        except Exception as error:
            self.notify_error(error)

    def kaggle_account(self):
        from .remote_training import kaggle_username

        return self.settings.value("kaggle_username", "", type=str) or kaggle_username()

    def configure_kaggle_account(self):
        from .cloud_accounts import kaggle_login_dialog

        username = kaggle_login_dialog(self)
        if username:
            self.settings.setValue("kaggle_username", username)
        return username

    def configure_colab_account(self):
        from .cloud_accounts import colab_login_dialog

        if not colab_login_dialog(self):
            return False
        choices = ["T4", "L4", "A100", "H100", "Automatic"]
        previous = self.settings.value("colab_accelerator", "T4", type=str)
        selected, accepted = QInputDialog.getItem(
            self, "Google Colab", "GPU (availability and compute-unit charges depend on your account):",
            choices, choices.index(previous) if previous in choices else 0, False,
        )
        if accepted:
            self.settings.setValue("colab_accelerator", selected)
        return accepted

    def _new_queue_entry(self, entry):
        self.selected_job_id = entry["id"]
        self.refresh_training()

    def run_queue(self):
        multiple = len(self._selected_queue_ids()) > 1
        try:
            if self.queue_controller.enabled or self.queue_controller.active_id:
                self.queue_controller.pause_queue()
            elif not multiple:
                self.queue_controller.start()
        except Exception as error:
            self.notify_error(error)
        if self.queue_controller.active_id and not multiple:
            self.selected_job_id = self.queue_controller.active_id
        self.refresh_training()

    def _child_action(self, action):
        rows = self._selected_queue_rows()
        if not rows or any(member is None for _, member in rows):
            return False
        groups = {}
        for identifier, member in rows:
            groups.setdefault(identifier, []).append(member)
        try:
            for identifier, members in groups.items():
                self.queue_controller.control_members(identifier, members, action)
        except Exception as error:
            self.notify_error(error)
        self.refresh_training()
        return True

    def pause_training(self):
        if self._child_action("pause"):
            return
        errors = []
        for entry in self._queue_action_entries():
            if self._can_pause_queue_entry(entry):
                try:
                    self.queue_controller.pause(entry["id"])
                except Exception as error:
                    errors.append(f"{entry['name']}: {error}")
        self.refresh_training()
        if errors:
            self.notify_error("\n".join(errors))

    def stop_training(self):
        if self._child_action("stop"):
            return
        if self.selected_job_id:
            entry = self.queue_controller.store.get(self.selected_job_id)
            if entry and entry.get("device") == "kaggle" and entry["state"] in ACTIVE:
                state = read_json(Path(entry["job"]) / "remote.json", {})
                if state.get("kernel_requested") or state.get("submitted"):
                    self.open_remote_notebook()
                    QMessageBox.information(self, "Cancel Kaggle training",
                        "Cancel the running or queued version in Kaggle Active Events. "
                        "ParaNAM will monitor until Kaggle confirms cancellation. "
                        "Do not delete the notebook or dataset.")
                    return
            try:
                self.queue_controller.stop(self.selected_job_id)
            except ValueError as error:
                if entry and entry.get("device") == "kaggle":
                    self.open_remote_notebook()
                self.notify_error(error)
            self.refresh_training()

    def resume_training(self):
        if self._child_action("resume"):
            return
        resumed = False
        errors = []
        entries = self._queue_action_entries()
        multiple = len(entries) > 1
        for entry in entries:
            if not self._can_resume_queue_entry(entry, multiple=multiple):
                continue
            try:
                from .member_control import holds
                if (entry.get("device") not in REMOTE_DEVICES
                        and len(self._cached_job_json(entry["job"], "spec.json").get("static_captures") or []) > 1
                        and holds(entry["job"])):
                    self.queue_controller.control_members(entry["id"], None, "resume")
                else:
                    self.queue_controller.store.prepare_resume(entry["id"])
                    resumed = True
            except Exception as error:
                errors.append(f"{entry['name']}: {error}")
        if resumed:
            try:
                if multiple:
                    self.queue_controller.start(resume_paused=False)
                else:
                    self.queue_controller.start()
            except Exception as error:
                errors.append(str(error))
        self.refresh_training()
        if errors:
            self.notify_error("\n".join(errors))

    def move_job(self, offset):
        selected = self._selected_queue_ids()
        if selected and self.queue_controller.store.move_many(selected, offset):
            self.refresh_training()

    def remove_job(self):
        store = self.queue_controller.store
        entries = [entry for entry in self._queue_action_entries() if entry["state"] not in ACTIVE]
        if not entries or self.queue_controller.preparing:
            return
        dialog = QMessageBox(self)
        dialog.setWindowTitle("Remove training job")
        dialog.setTextFormat(Qt.TextFormat.PlainText)
        target = entries[0]["name"] if len(entries) == 1 else f"{len(entries)} training jobs"
        dialog.setText(f"Remove {target} from the queue?")
        dialog.setInformativeText(
            "Deleting training data removes the job snapshot, checkpoints and "
            "intermediate files. Original recordings and exported models are kept."
        )
        only = dialog.addButton("Remove from queue only", QMessageBox.ButtonRole.AcceptRole)
        delete = dialog.addButton(
            "Remove from queue and delete training data", QMessageBox.ButtonRole.DestructiveRole
        )
        cancel = dialog.addButton(QMessageBox.StandardButton.Cancel)
        dialog.setDefaultButton(cancel)
        dialog.setEscapeButton(cancel)
        dialog.exec()
        selected = dialog.clickedButton()
        if selected not in (only, delete):
            return
        table = self.queue_table
        scroll = [(bar, bar.value()) for bar in (table.verticalScrollBar(), table.horizontalScrollBar())]
        row = next((i for i, entry in enumerate(store.entries()) if entry["id"] == self.selected_job_id), 0)
        errors = []
        for entry in entries:
            try:
                store.remove(entry["id"], delete_training_data=selected is delete)
            except Exception as error:
                errors.append(f"{entry['name']}: {error}")
        remaining = store.entries()
        if remaining and not any(entry["id"] == self.selected_job_id for entry in remaining):
            selected_ids = set(self._selected_queue_ids())
            nearby = remaining[min(max(0, row), len(remaining) - 1)]
            self.selected_job_id = next(
                (entry["id"] for entry in remaining if entry["id"] in selected_ids), nearby["id"]
            )
        self.refresh_training()
        for bar, position in scroll:
            bar.setValue(position)
        if errors:
            self.notify_error("\n".join(errors))

    def open_capture_round(self):
        try:
            entry = self.queue_controller.store.get(self.selected_job_id)
            if entry:
                self._attach(
                    self.queue_controller.store.capture_round(self.selected_job_id)
                )
                self.navigate(2)
        except Exception as error:
            self.notify_error(error)

    def retrain_training(self):
        if self.busy() or self.queue_controller.preparing:
            return
        try:
            workspace = self.queue_controller.store.retrain(self.selected_job_id, member=self._selected_static_member())
            self._attach(workspace, register_recent=False)
            self.navigate(3)
        except Exception as error:
            self.notify_error(error)

    def open_remote_notebook(self):
        entry = self.queue_controller.store.get(self.selected_job_id) if self.selected_job_id else None
        if not entry:
            return
        provider = entry.get("device")
        if provider == "kaggle":
            state = read_json(Path(entry["job"]) / "remote.json", {})
            reference = state.get("kernel_reference", state.get("reference"))
            if reference:
                QDesktopServices.openUrl(QUrl("https://www.kaggle.com/code/" + reference))
        elif provider == "colab_auto":
            QDesktopServices.openUrl(QUrl("https://colab.research.google.com/"))
        elif provider == "colab":
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(entry["job"]) / "remote")))
            QDesktopServices.openUrl(QUrl(COLAB_URL))

    def show_queue_context_menu(self, point):
        table = self.queue_table
        item = table.itemAt(point)
        if item is None:
            return
        entry_id = item.data(Qt.ItemDataRole.UserRole)
        entry = self.queue_controller.store.get(entry_id)
        if entry is None:
            return
        if not item.isSelected():
            table.setCurrentCell(item.row(), 0, QItemSelectionModel.SelectionFlag.ClearAndSelect
                                 | QItemSelectionModel.SelectionFlag.Rows)
        selected_ids = self._selected_queue_ids()
        menu = QMenu(table)
        rename = menu.addAction("Rename…") if len(selected_ids) <= 1 else None
        change = menu.addAction("Change total epochs…")
        # The live worker adopts new epoch targets at batch boundaries.
        # Keep the action available for running and starting jobs too.
        provider = entry.get("device")
        spec = self._cached_job_json(entry["job"], "spec.json")
        scatter = menu.addAction("Best checkpoint ESR by controls…") if len(selected_ids) == 1 and not spec.get("static_captures") and entry.get("kind") == "parametric" and spec.get("model") else None
        change.setEnabled(provider not in REMOTE_DEVICES or entry["state"] == "queued" or
                          (entry["state"] == "completed" and
                           (spec.get("transfer_local_state") or spec.get("restore_colab_checkpoint"))))
        switch = menu.addAction("Switch training device") if len(selected_ids) <= 1 else None
        if switch is not None:
            from .device_transfer import switch_options
            switch.setEnabled(bool(switch_options(entry)))
        notebook = import_colab = reset_kaggle = None
        job = Path(entry["job"])
        if provider == "colab" and entry["state"] == "awaiting_colab":
            notebook = menu.addAction("Open Colab package…")
            import_colab = menu.addAction("Import Colab results…")
        elif provider == "colab_auto":
            notebook = menu.addAction("Open Colab / Manage sessions")
        elif provider == "kaggle" and (job / "remote.json").is_file():
            notebook = menu.addAction("Open Kaggle notebook")
            from .kaggle_interactive import can_reset_unlaunched_session
            if (not self.queue_controller.is_active(entry_id)
                    and can_reset_unlaunched_session(read_json(job / "remote.json", {}))):
                reset_kaggle = menu.addAction("Reset failed Kaggle allocation")
        selected = menu.exec(table.viewport().mapToGlobal(point))
        if rename is not None and selected == rename:
            self.rename_queue_job(entry_id)
        elif scatter is not None and selected == scatter:
            from .checkpoint_esr_dialog import CheckpointESRDialog
            dialog = CheckpointESRDialog(entry["job"], entry["name"], self)
            dialog.show()
        elif selected == change:
            self.change_queue_total_epochs(entry_id, selected_ids=selected_ids)
        elif switch is not None and selected == switch:
            self.choose_training_device(entry_id)
        elif reset_kaggle is not None and selected == reset_kaggle:
            answer = QMessageBox.question(
                self, "Reset Kaggle allocation",
                "Stop any previous session for this notebook in Kaggle first. "
                "Have you confirmed there is no active session? "
                "The local checkpoint and private dataset will be kept.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer == QMessageBox.StandardButton.Yes:
                try:
                    from .kaggle_interactive import reset_unlaunched_session
                    if self.queue_controller.is_active(entry_id):
                        raise RuntimeError("The training is already active.")
                    reset_unlaunched_session(job)
                    self.refresh_training()
                except Exception as error:
                    self.notify_error(error)
        elif notebook is not None and selected == notebook:
            if provider == "colab":
                QMessageBox.information(
                    self, "Google Colab",
                    "In Colab, upload ParaNAM-Colab.ipynb from the job folder and choose a GPU runtime. "
                    "Run the notebook and select paranam-input.zip when prompted. "
                    "Then import the result ZIP from this queue row.",
                )
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(job / "remote")))
                QDesktopServices.openUrl(QUrl(COLAB_URL))
            elif provider == "colab_auto":
                QDesktopServices.openUrl(QUrl("https://colab.research.google.com/"))
            else:
                remote_state = read_json(job / "remote.json", {})
                reference = remote_state.get("kernel_reference", remote_state.get("reference"))
                if reference:
                    QDesktopServices.openUrl(QUrl("https://www.kaggle.com/code/" + reference))
        elif import_colab is not None and selected == import_colab:
            filename, _ = QFileDialog.getOpenFileName(self, "Import Colab result", "", "ParaNAM result (*.zip)")
            if filename:
                from .remote_training import import_result

                try:
                    import_result(job, Path(filename))
                    self.queue_controller.store.update(entry_id, state="completed")
                    self.refresh_training()
                except Exception as error:
                    self.notify_error(error)

    def choose_training_device(self, identifier):
        from .device_transfer import switch_options
        entry = self.queue_controller.store.get(identifier)
        options = switch_options(entry)
        if not options:
            return
        from .fast_cpu_options import DEVICE_LABELS
        labels = dict(DEVICE_LABELS)
        choices = [labels[device] for device in options]
        chosen, ok = QInputDialog.getItem(self, "Switch training device",
                                        "Select the device for this training instance:", choices, 0, False)
        if not ok:
            return
        device = options[choices.index(chosen)]
        accelerator = None
        username = None
        try:
            if device == "gpu" and not self.queue_controller._auto_has_gpu():
                raise ValueError("No compatible local GPU is available.")
            if device == "colab_auto":
                from .cloud_accounts import colab_signed_in
                if not colab_signed_in() and not self.configure_colab_account():
                    return
                accelerator = self.settings.value("colab_accelerator", "T4", type=str)
                if QMessageBox.question(self, "Google Colab",
                    f"Transfer this training instance and its checkpoint to Colab ({accelerator})? "
                    "Captures will be uploaded and Google may charge compute units.") != QMessageBox.StandardButton.Yes:
                    return
            if device == "kaggle":
                username = self.kaggle_account() or self.configure_kaggle_account()
                if not username:
                    return
            self.queue_controller.switch_device(identifier, device, colab_accelerator=accelerator,
                                                kaggle_username=username)
            self.refresh_training()
        except Exception as error:
            self.notify_error(error)

    def rename_queue_job(self, identifier):
        """Edit the Name field of the selected job's actual model metadata."""
        entry = self.queue_controller.store.get(identifier)
        if entry is None:
            return
        spec = self._cached_job_json(entry["job"], "spec.json")
        captures = spec.get("static_captures") or []
        model_name = (
            captures[0].get("name", "")
            if captures
            else spec.get("model", {}).get("metadata", {}).get("name", "")
        )
        current = model_name or entry["name"]
        name, accepted = QInputDialog.getText(
            self, "Rename training job", "Job name:", text=current
        )
        if not accepted:
            return
        try:
            self.queue_controller.store.rename(identifier, name)
            self.selected_job_id = identifier
            self.refresh_training()
        except Exception as error:
            self.notify_error(error)

    def change_queue_total_epochs(self, identifier, *, selected_ids=()):
        entry = self.queue_controller.store.get(identifier)
        if not entry:
            return
        multiple = len(selected_ids) > 1
        job = Path(entry["job"])
        spec = read_json(job / "spec.json", {})
        progress = read_json(job / "progress.json", {})
        if not spec and not multiple:
            self.notify_error("Training specifications are unavailable.")
            return
        current = int(spec.get("preferences", {}).get("epochs", 1))
        minimum = 1 if multiple else max(1, self._queue_epoch_floor(entry, spec, progress))
        value, accepted = QInputDialog.getInt(
            self, "Change total epochs",
            "Total epochs for eligible selected jobs:" if multiple
            else f"Total epochs (at least {minimum} already completed):",
            current, minimum, 1000000, 1,
        )
        if accepted:
            errors = []
            store = self.queue_controller.store
            for job_id in selected_ids if multiple else (identifier,):
                selected = store.get(job_id)
                if selected is None:
                    continue
                try:
                    if multiple:
                        path = Path(selected["job"])
                        options = read_json(path / "spec.json", {})
                        if not options or value < self._queue_epoch_floor(
                            selected, options, training.job_progress(path)
                        ):
                            continue
                    store.set_total_epochs(job_id, value)
                except Exception as error:
                    errors.append(f"{selected['name']}: {error}")
            self._queue_json_cache.clear()
            self.refresh_training()
            if errors:
                self.notify_error("\n".join(errors))

    def select_queue_job(self):
        selected = self._selected_queue_rows()
        item = self.queue_table.item(self.queue_table.currentRow(), 0)
        key = self._queue_item_key(item)
        self._queue_selection_empty = not selected
        self._queue_selected_row = key if key in selected else (selected[0] if selected else None)
        self.selected_job_id = self._queue_selected_row[0] if self._queue_selected_row else None
        self._log_content = ""
        self.details.clear()
        self._log_reader = None
        self.refresh_training()

    def toggle_static_queue_batch(self, item):
        key = self._queue_item_key(item)
        if not key or key[1] is not None:
            return
        identifier = key[0]
        entry = self.queue_controller.store.get(identifier)
        if not entry or entry["kind"] != "static":
            return
        captures = self._cached_job_json(entry["job"], "spec.json").get("static_captures") or []
        if len(captures) < 2:
            return
        if identifier in self._expanded_static_jobs:
            self._expanded_static_jobs.remove(identifier)
        else:
            self._expanded_static_jobs.add(identifier)
        self.refresh_training()

    @staticmethod
    def _queue_date(timestamp):
        return time.strftime("%d/%m/%Y %H:%M", time.localtime(timestamp)) if timestamp else "-"

    def _completed_static_members(self, entry, spec, progress):
        total = len(spec.get("static_captures") or [])
        if entry["state"] == "completed":
            return set(range(total))
        completed = set(progress.get("completed_members") or []).intersection(range(total))
        # Live epoch-target changes can temporarily leave older completion
        # records in the worker's progress. Do not count those members until
        # they have reached the new target.
        target = spec.get("preferences", {}).get("epochs")
        results = progress.get("member_results") or {}
        if target is not None:
            for index in tuple(completed):
                epoch = results.get(str(index), {}).get("completed_epoch")
                if epoch is None:
                    epoch = self._cached_job_json(entry["job"], f"resume-{index}.json").get("completed_epoch")
                if epoch is not None and epoch < target:
                    completed.remove(index)
        return completed

    def _static_member_progress(self, entry, spec, progress, index, *, completed=None):
        """Read only this member's metrics/history, never the previous member's live data."""
        if completed is None:
            completed = self._completed_static_members(entry, spec, progress)
        result = (progress.get("member_results") or {}).get(str(index), {})
        saved = self._cached_job_json(entry["job"], f"resume-{index}.json")
        finished = index in completed
        active = not finished and index == int(progress.get("member") or 0)
        from .member_control import holds
        held = holds(entry["job"]).get(str(index))
        parent_state = entry["state"]
        if finished:
            state = "completed"
        elif parent_state in ("pausing", "stopping", "paused", "stopped"):
            state = parent_state if active else ("paused" if parent_state in ("pausing", "paused") else "stopped")
            if not read_json(Path(entry["job"]) / "command.json", {}).get("action"):
                state = held or ("queued" if not active else state)
        elif held:
            state = (("pausing" if held == "paused" else "stopping")
                     if active and self.queue_controller.is_local_active(entry["id"]) else held)
        else:
            state = parent_state if active else "queued"
        metrics = dict(saved)
        if finished:
            metrics.update(result)
        history_member = progress.get("esr_history_member", progress.get("member", 0))
        if history_member == index:
            if active:
                metrics.update(progress)
            if progress.get("esr_history") and (active or not metrics.get("esr_history")):
                metrics["esr_history"] = progress["esr_history"]
        epoch = metrics.get("epoch") if active and history_member == index else metrics.get("completed_epoch")
        if epoch is None:
            epoch = saved.get("completed_epoch", 0)
        if finished and not epoch:
            epoch = spec.get("preferences", {}).get("epochs", 0)
        best = metrics.get("best_validation") or {}
        metrics.update(
            status=state, epoch=epoch, epochs=spec.get("preferences", {}).get("epochs", 1),
            member=index, members=len(spec.get("static_captures") or []),
            best_esr=best.get("full", metrics.get("best_esr")),
            best_train_esr=best.get("train_full", metrics.get("best_train_esr")),
            completed_at=result.get("completed_at") if finished else None,
        )
        return metrics, finished, active

    def _static_child_rows(self, row, entry, spec, progress, completed):
        table = self.queue_table
        for index, capture in enumerate(spec.get("static_captures") or []):
            metrics, finished, _ = self._static_member_progress(
                entry, spec, progress, index, completed=completed
            )
            state = metrics["status"].replace("_", " ").title()
            epoch = metrics["epoch"]
            completed_at = metrics["completed_at"]
            if finished and not completed_at:
                try:
                    completed_at = (Path(entry["job"]) / f"resume-{index}.json").stat().st_mtime
                except OSError:
                    pass
            values = (
                "    ↳ " + capture.get("name", f"Training {index+1}"), "", "A2 static",
                device_label(preferred_device(entry, spec), progress), state,
                f"{epoch} / {spec.get('preferences', {}).get('epochs', '—')}",
                " / ".join("—" if value is None else f"{value:.5f}" for value in
                           (metrics.get("best_esr"), metrics.get("best_train_esr"))),
                self._queue_date(entry.get("created_at")), self._queue_date(completed_at) if finished else "-",
            )
            for column, value in enumerate(values):
                item = table.item(row + index, column)
                if item is None:
                    item = QTableWidgetItem()
                    table.setItem(row + index, column, item)
                item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                item.setData(Qt.ItemDataRole.UserRole, entry["id"])
                item.setData(Qt.ItemDataRole.UserRole + 1, index)
                item.setText(value)
                item.setForeground(self._queue_state_color(metrics["status"]))
                item.setToolTip("Static batch member; queue actions apply to the parent job.")

    def refresh_queue(self):
        entries = self.queue_controller.store.entries()
        live_jobs = {str(Path(entry["job"])) for entry in entries}
        self._queue_json_cache = {
            key: value
            for key, value in self._queue_json_cache.items()
            if str(Path(key).parent) in live_jobs
        }
        if self.selected_job_id:
            self._queue_selection_empty = False
        if not getattr(self, "_queue_selection_empty", False) and not any(
            e["id"] == self.selected_job_id for e in entries
        ):
            self.selected_job_id = self.queue_controller.active_id or (
                entries[-1]["id"] if entries else None
            )
        table = self.queue_table
        previous_selection = self._selected_queue_rows()
        current_key = getattr(self, "_queue_selected_row", None)
        if current_key is None or current_key[0] != self.selected_job_id:
            current_key = (self.selected_job_id, None) if self.selected_job_id else None
            previous_selection = ()
        self._queue_selected_row = current_key
        table.blockSignals(True)
        self._expanded_static_jobs.intersection_update(entry["id"] for entry in entries)
        specs = {e["id"]: self._cached_job_json(e["job"], "spec.json") for e in entries}
        row_ids = tuple(key for e in entries for key in
                        [(e["id"], None)] + ([(e["id"], i) for i in range(len(specs[e["id"]].get("static_captures") or []))]
                        if e["id"] in self._expanded_static_jobs else []))
        row_positions = {key: i for i, key in enumerate(row_ids)}
        if current_key not in row_positions:
            current_key = (self.selected_job_id, None) if self.selected_job_id else None
        self._queue_selected_row = current_key
        selected_rows = {key for key in previous_selection if key in row_positions}
        if current_key not in selected_rows:
            selected_rows = {current_key} if current_key in row_positions else set()
        rebuild = row_ids != getattr(self, "_queue_row_ids", ())
        if rebuild:
            table.clearContents()
            table.setRowCount(len(row_ids))
            self._queue_row_ids = row_ids
            table.clearSelection()
        pending = 0
        selected = None
        for entry in entries:
            row = row_positions[(entry["id"], None)]
            progress = self._cached_job_json(entry["job"], "progress.json")
            state = entry["state"]
            if state == "queued":
                pending += 1
            # Queue ESR always describes the full model. Newer jobs persist
            # the validation and train metrics together; retain compatibility
            # with older progress files that only recorded best_esr.
            best_validation = progress.get("best_validation") or {}
            validation_esr = best_validation.get("full", progress.get("best_esr"))
            train_esr = best_validation.get(
                "train_full", progress.get("best_train_esr")
            )
            spec = specs[entry["id"]]
            captures = spec.get("static_captures") or []
            model_name = (
                captures[0].get("name", "")
                if captures
                else spec.get("model", {}).get("metadata", {}).get("name", "")
            )
            batch = len(captures) > 1
            if batch:
                arrow = "▾" if entry["id"] in self._expanded_static_jobs else "▸"
                model_name = f"{arrow} {model_name or entry['name']} ({len(captures)})"
            completed = self._completed_static_members(entry, spec, progress) if batch else set()
            completed_count = len(completed)
            all_completed = state == "completed" or (batch and completed_count == len(captures))
            completed_at = (
                entry.get("completed_at") or progress.get("completed_at")
                if state == "completed" else None
            )
            if all_completed and not completed_at and batch:
                completed_at = max(
                    (result.get("completed_at") or 0
                     for result in (progress.get("member_results") or {}).values()),
                    default=0,
                )
            if all_completed and not completed_at:
                try:
                    completed_at = (Path(entry["job"]) / "progress.json").stat().st_mtime
                except OSError:
                    pass
            values = (
                model_name or "—",
                entry["name"],
                "A2 static" if entry["kind"] == "static" else "Parametric",
                device_label(preferred_device(entry, spec), progress),
                "Switching device…" if entry.get("switch_device") else state.replace("_", " ").title(),
                "" if batch else f"{progress.get('epoch', 0)} / {progress.get('epochs', '—')}",
                "" if batch else " / ".join(
                    "—" if metric is None else f"{metric:.5f}"
                    for metric in (validation_esr, train_esr)
                ),
                self._queue_date(entry.get("created_at")),
                self._queue_date(completed_at) if all_completed else (
                    f"{completed_count}/{len(captures)}" if batch else "-"
                ),
            )
            for column, value in enumerate(values):
                item = table.item(row, column)
                if item is None:
                    item = QTableWidgetItem()
                    table.setItem(row, column, item)
                if item.text() != value:
                    item.setText(value)
                item.setData(Qt.ItemDataRole.UserRole, entry["id"])
                item.setData(Qt.ItemDataRole.UserRole + 1, None)
                tooltip = f"{entry['project']}\n{entry['job']}"
                if item.toolTip() != tooltip:
                    item.setToolTip(tooltip)
                item.setForeground(self._queue_state_color(state))
            if entry["id"] in self._expanded_static_jobs:
                self._static_child_rows(row + 1, entry, spec, progress, completed)
            if entry["id"] == self.selected_job_id:
                selected = entry
        # Restore member selection by stable (batch id, member index), including
        # after a batch is moved, expanded/collapsed, or the queue is refreshed.
        if set(self._selected_queue_rows()) != selected_rows:
            table.clearSelection()
            for key in row_ids:
                if key in selected_rows:
                    table.selectionModel().select(
                        table.model().index(row_positions[key], 0),
                        QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows,
                    )
        if current_key in row_positions:
            table.selectionModel().setCurrentIndex(
                table.model().index(row_positions[current_key], 0),
                QItemSelectionModel.SelectionFlag.NoUpdate,
            )
        table.blockSignals(False)
        # Do not auto-fit columns on polling or selection: even for idle queues
        # it forces synchronous O(rows * columns) measurements every 600 ms.
        self.job = Path(selected["job"]) if selected else None
        self.process = self.queue_controller.process_for(selected["id"]) if selected else None
        if selected and getattr(self, "_resume_entry_id", None) != selected["id"]:
            spec = self._cached_job_json(self.job, "spec.json")
            self.resume_batch_size.setValue(
                spec.get("preferences", {}).get("batch_size", 16)
            )
            self.resume_device.setCurrentIndex(
                max(
                    0,
                    self.resume_device.findData(
                        __import__("paranam.fast_cpu_options", fromlist=["canonical_device"])
                        .canonical_device(spec.get("preferences", {}).get("device", "gpu"))[0]
                        if spec.get("preferences", {}).get("device", "gpu") != "auto" else "auto"
                    ),
                )
            )
            self._resume_entry_id = selected["id"]
        return selected

    def _cached_job_json(self, job, filename):
        """Avoid reopening immutable specs and unchanged progress on each poll."""
        path = Path(job) / filename
        try:
            info = path.stat()
            stamp = (info.st_ino, info.st_ctime_ns, info.st_mtime_ns, info.st_size)
        except OSError:
            # read_json can recover a just-created backup file. Do not cache
            # absence, or polling could hide that recovery from the user.
            return read_json(path, {}, tolerate_corrupt=True)
        key = str(path)
        cached = self._queue_json_cache.get(key)
        from .recovery import is_blocked

        if cached is not None and cached[0] == stamp and not is_blocked(path):
            return cached[1]
        data = read_json(path, {}, tolerate_corrupt=True)
        # An empty result can mean a transient/corrupt write. Re-read it on
        # the next poll so read_json still has a chance to recover a backup.
        if data and not data.get("recovery_required") and not is_blocked(path):
            self._queue_json_cache[key] = (stamp, data)
        else:
            self._queue_json_cache.pop(key, None)
        return data

    def refresh_training(self):
        if not hasattr(self, "queue_table") or getattr(self, "_foreground_calculation", False):
            return
        self.queue_controller.tick()
        active_id = self.queue_controller.active_id
        previous_active = getattr(self, "_last_active_id", None)
        if active_id and not getattr(self, "_queue_selection_empty", False) and len(self._selected_queue_rows()) <= 1 and self._selected_static_member() is None and (
            not self.selected_job_id or (self.selected_job_id == previous_active
                                        and not self.queue_controller.is_local_active(self.selected_job_id))
        ):
            self.selected_job_id = active_id
        self._last_active_id = active_id
        selected = self.refresh_queue()
        if self._queue_hide_details():
            self._elapsed_clock.update(None, 0, False)
            self.queue_seconds_timer.stop()
        elif selected:
            self._render_job_progress()
        else:
            self._elapsed_clock.update(None, 0, False)
            self.queue_seconds_timer.stop()
            self.training_status.setText(
                "Add training from a project. Each instance keeps its own captures, settings and checkpoints."
            )
            self.esr_chart.set_history([])
            for metric in self.metrics.values():
                metric.setText("—")
            self.train_progress.setValue(0)
        self.update_enabled()
        if (
            self._close_after_pause
            and not self.queue_controller.active_id
            and not self.queue_controller.preparing
            and not self.worker
            and not getattr(self, "play_worker", None)
            and not getattr(self, "play_loader", None)
            and not getattr(self, "ir_loader", None)
            and not getattr(self, "export_worker", None)
        ):
            self.close()

    def open_models(self):
        entry = (
            self.queue_controller.store.get(self.selected_job_id)
            if self.selected_job_id
            else None
        )
        directory = None
        if entry:
            spec = read_json(
                Path(entry["job"]) / "spec.json", {}, tolerate_corrupt=True
            )
            if not spec:
                self.notify_error(
                    ValueError("Reconnect the drive containing this training instance.")
                )
                return
            directory = Path(
                spec.get("models_directory", str(Path(spec["project"]) / "models"))
            )
        elif self.workspace:
            directory = self.workspace.directory / "models"
        if directory:
            directory.mkdir(parents=True, exist_ok=True)
            self.remember_directory(directory, True)
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(directory)))

    def update_enabled(self, *_):
        if not hasattr(self, "queue_table"):
            return
        self.refresh_recovery_notice()
        self._sync_capture_audio_hold()
        self._sync_settings_audio()
        active, present = self.busy(), self.workspace is not None
        if hasattr(self, "_capture_filters"):
            for i, widget in enumerate(self._capture_filters):
                widget.setEnabled(present and not active and
                                  (i >= 3 or self.workspace.project.capture_type != "static"))
        listening = getattr(self, "play_worker", None) is not None
        if hasattr(self, "play_transport_bar"):
            self.play_transport_bar.setVisible(
                self.pages.currentIndex() != 5 and listening
            )
            self.footer_note.setVisible(
                self.pages.currentIndex() != 5 and not listening
            )
        for widget in (
            self.new_button,
            self.import_dataset_button,
            self.open_button,
            self.recent,
            self.audio_card,
            self.calibration_card,
        ):
            widget.setEnabled(not active)
        for widget in (
            self.control_card,
            self.plan_card,
            self.signal_card,
            self.training_settings,
        ):
            widget.setEnabled(present and not active)
        # Metadata can be saved without touching the active capture stream.
        self.metadata_card.setEnabled(present)
        self.static_card.setEnabled(present and not active)
        self.route_button.setEnabled(
            not active and self.device.currentData() is not None
        )
        preparing = self.queue_controller.preparing is not None
        preparing_here = (
            preparing
            and present
            and self.queue_controller.preparing.workspace.directory
            == self.workspace.directory
        )
        self.record_button.setEnabled(
            present
            and not active
            and not preparing_here
            and self.rig_ready.isChecked()
            and self.capture_table.currentRow() >= 0
            and not (
                self.capture_table.currentRow() < len(getattr(self, "_capture_entries", ()))
                and self._capture_entries[self.capture_table.currentRow()].synthetic_mute
            )
        )
        self.recheck_captures_button.setEnabled(
            present and not active and not preparing_here
            and not (
                "_queue_source_project" in self.workspace.preferences
                and ("_retrain_source_job" not in self.workspace.preferences
                     or (self.workspace.directory.name == "project"
                         and (self.workspace.directory.parent / "spec.json").is_file()))
            )
            and any(e.status == "captured" and not e.synthetic_mute
                    for e in self.workspace.project.entries)
        )
        self.load_capture_button.setEnabled(
            present and not active and not preparing_here
            and self.workspace.project.capture_type == "static"
        )
        self.delete_static_button.setEnabled(
            present
            and self.workspace.project.capture_type == "static"
            and not active
            and not preparing_here
            and self.capture_table.selectionModel().hasSelection()
        )
        info = self.device.currentData()
        self.asio_settings_button.setVisible(info is not None and info.host_api == "ASIO")
        self.asio_settings_button.setEnabled(not active and not listening)
        self.rig_ready.setEnabled(present and not active and not preparing_here)
        self.capture_table.setEnabled(True)
        self.capture_table.selection_locked = self.worker is not None
        self.cancel_button.setEnabled(self.worker is not None)
        if hasattr(self, "play_start"):
            play_idle = self.play_worker is None and self.play_loader is None
            self.play_start.setVisible(True)
            self.play_stop.hide()
            self.play_quick_stop.setEnabled(listening and self.play_stop.isEnabled())
            self.play_start.setEnabled(
                self._play_ready and self.play_loader is None and self.worker is None
            )
            self.preview_start.setEnabled(self.play_start.isEnabled())
            for mode, widget in (
                ("instrument", self.play_start),
                ("recording", self.preview_start),
            ):
                checked = listening and self._play_input_mode == mode
                widget.blockSignals(True)
                widget.setChecked(checked)
                widget.blockSignals(False)
                widget.setProperty("playing", checked)
                widget.style().unpolish(widget)
                widget.style().polish(widget)
            self.play_open.setEnabled(self.play_loader is None and self.worker is None)
            self.play_refresh.setEnabled(
                self.play_loader is None and self.worker is None
            )
            self.play_model.setEnabled(self.play_loader is None and self.worker is None)
        ready = present and self.workspace.training_ready()
        self.next_button.setEnabled(
            present and not active and (self.pages.currentIndex() != 2 or ready)
        )
        self.train_button.setEnabled(ready and not active and not preparing)
        self.train_button.setText(
            "Preparing training…" if preparing else "Add to queue"
        )
        entries = self.queue_controller.store.entries()
        entry = next((e for e in entries if e["id"] == self.selected_job_id), None)
        state = entry["state"] if entry else None
        running = bool(entry and self.queue_controller.is_local_active(entry["id"]))
        selected = self._queue_action_entries(entries)
        multiple = len(selected) > 1
        queue_running = bool(self.queue_controller.enabled or self.queue_controller.active_id)
        pausing_queue = bool(
            self.queue_controller.active_id
            and not self.queue_controller.enabled
            and self.queue_controller.paused_queue_id
        )
        self.queue_start_button.setText(
            "Pausing queue…" if pausing_queue else (
                "Pause queue" if queue_running or multiple else "Start queue"
            )
        )
        self.queue_start_button.setEnabled(not pausing_queue and (
            queue_running if multiple else (
                bool(self.queue_controller.active_id)
                or any(e["state"] == "queued" for e in entries)
                or bool(self.queue_controller.paused_queue_id)
            )
        ))
        self.pause_button.setEnabled(any(self._can_pause_queue_entry(e) for e in selected))
        cloud_active = bool(entry and entry.get("device") in ("kaggle", "colab_auto")
                            and self.queue_controller.is_active(entry["id"]))
        self.stop_button.setEnabled(
            not multiple and (state == "queued" or (state == "paused" and entry and len(self._cached_job_json(entry["job"], "spec.json").get("static_captures") or []) > 1) or running and state != "stopping"
                or cloud_active and state not in ("pausing", "stopping"))
        )
        provider = entry.get("device") if entry else None
        self.open_remote_button.setVisible(not multiple and provider in REMOTE_DEVICES)
        self.open_remote_button.setEnabled(not multiple and bool(entry) and (
            provider == "colab_auto" or
            provider == "colab" and (Path(entry["job"]) / "remote" / "ParaNAM-Colab.ipynb").is_file() or
            provider == "kaggle" and (Path(entry["job"]) / "remote.json").is_file()))
        self.open_remote_button.setText("Open Kaggle notebook" if provider == "kaggle" else "Open Colab")
        exporting = getattr(self, "export_worker", None) is not None
        from .recovery import is_blocked

        resumable = any(self._can_resume_queue_entry(e, multiple=multiple) for e in selected)
        self.resume_button.setText("Retry" if not multiple and state == "failed" else "Resume")
        self.resume_button.setEnabled(resumable)
        self.retrain_button.setEnabled(
            not multiple and state in FINISHED | {"queued", "starting", "running"} and not active and not preparing
        )
        child_rows = self._selected_queue_rows()
        if entry and child_rows and all(member is not None for _, member in child_rows):
            states = []
            for identifier, index in child_rows:
                selected_entry = self.queue_controller.store.get(identifier)
                if selected_entry and selected_entry.get("device") not in REMOTE_DEVICES:
                    selected_spec = self._cached_job_json(selected_entry["job"], "spec.json")
                    selected_progress = training.job_progress(selected_entry["job"])
                    metrics, _, _ = self._static_member_progress(selected_entry, selected_spec, selected_progress, index)
                    states.append(metrics["status"])
            self.pause_button.setEnabled(any(v in ("queued", "starting", "running") for v in states))
            self.stop_button.setEnabled(any(v in ("queued", "starting", "running", "paused") for v in states))
            self.resume_button.setEnabled(any(v in ("paused", "stopped", "failed", "interrupted") for v in states) and not exporting)
            self.retrain_button.setEnabled(len(child_rows) == 1 and not preparing and not self.busy())
        # GPU/CPU are the cpugrad devices now, not a reason to disable the
        # resume batch/device choices (NATIVE_TRAINING_DEVICES used to mean
        # only fast_cpu/vulkan).  Cloud jobs resume on their provider.
            local = self.resume_device.currentData() in ("auto", "gpu", "cpu")
        self.resume_batch_size.setEnabled(not multiple and resumable and local)
        self.resume_device.setEnabled(not multiple and resumable and local)
        self.resume_options_widget.hide()
        self.remove_job_button.setEnabled(
            not preparing and any(e["state"] not in ACTIVE for e in selected)
        )
        selected_ids = {e["id"] for e in selected}
        rows = [i for i, e in enumerate(entries) if e["id"] in selected_ids]
        contiguous = bool(rows) and rows[-1] - rows[0] + 1 == len(rows)
        self.job_up.setEnabled(contiguous and rows[0] > 0)
        self.job_down.setEnabled(contiguous and rows[-1] < len(entries) - 1)
        capture_round = not multiple and state == "needs_captures"
        self.capture_round_button.setEnabled(capture_round and not active)
        self.models_button.setEnabled(not multiple and bool(entry))
        # Keep the original layout items (including their stretch factors)
        # participating in geometry calculation even while their contents are hidden.
        # Conditional rows retain space only if visible before multi-selection.
        details = (
            (self.capture_round_button, capture_round),
            (self.training_status, True),
            *((card, True) for card in self.queue_metric_cards),
            (self.train_progress, True),
            (self.export_status, bool(self.export_status.text())),
            (self.training_tabs, True),
        )
        spec = self._cached_job_json(self.job, "spec.json") if self.job else {}
        hide_details = self._queue_hide_details(spec)
        was_hidden = getattr(self, "_queue_details_hidden", False)
        for widget, visible in details:
            if hide_details != was_hidden:
                policy = widget.sizePolicy()
                policy.setRetainSizeWhenHidden(hide_details and not widget.isHidden())
                widget.setSizePolicy(policy)
            widget.setVisible(not hide_details and visible)
        self._queue_details_hidden = hide_details
        extension = training.intermediate_export_extension(spec) if spec else ".nam"
        self.export_best_button.setText(
            "Export best PNAM" if extension == ".pnam" else "Export best NAM"
        )
        request = read_json(self.job / "export-request.json", {}) if self.job else {}
        result = read_json(self.job / "export-result.json", {}) if self.job else {}
        queued_pnam = bool(spec and state == "queued" and extension == ".pnam")
        self.export_best_button.setEnabled(
            not multiple and not exporting
            and (queued_pnam or (
                (running or state in FINISHED)
                and training.job_progress(self.job).get("best_esr") is not None
            ))
            and (not running or not request or request.get("id") == result.get("id"))
        )
        self.custom_button.setEnabled(
            present and not active and self.signal_mode.currentData() == "custom"
        )
        if hasattr(self, "gpu_setup_button"):
            self.gpu_setup_button.setEnabled(
                not active and not self.queue_controller.active_id
            )
        if present:
            enabled = self.mode.currentData() == "active_learning" and not active
            self.rounds.setEnabled(enabled)
            self.additions.setEnabled(enabled)
        if is_blocked(self.queue_controller.store.path):
            self.train_button.setEnabled(False)
            if not self.queue_controller.active_id:
                self.queue_start_button.setEnabled(False)

    def closeEvent(self, event):
        if not self.stop_update_workers():
            self._close_after_pause = True
            event.ignore()
            return
        self._closing_settings_audio = True
        if getattr(self, "_audio_device_events", None) is not None:
            from PySide6.QtWidgets import QApplication

            QApplication.instance().removeNativeEventFilter(self._audio_device_events)
            self._audio_device_events.close()
            self._audio_device_events = None
        self._stop_settings_audio()
        self.device_timer.stop()
        self.queue_controller.enabled = False
        if getattr(self, "play_worker", None):
            self.stop_playback()
        if (
            self.queue_controller.active_id
            or self.worker
            or self.queue_controller.preparing
            or getattr(self, "play_worker", None)
            or getattr(self, "play_loader", None)
            or getattr(self, "ir_loader", None)
            or getattr(self, "export_worker", None)
        ):
            self._close_after_pause = True
            for identifier in tuple(self.queue_controller.local_ids.values()):
                if identifier:
                    self.queue_controller.pause(identifier)
            if self.worker:
                self.cancel_capture()
            event.ignore()
            return
        if self.workspace:
            if self._switch_edit_timer.isActive():
                self._switch_edit_timer.stop()
                self._finish_switch_positions_changed()
            self.workspace.save()
        self.queue_controller.detach_remote()
        self.close_audio()
        self.timer.stop()
        self.queue_seconds_timer.stop()
        self.settings.setValue("window_geometry", self.saveGeometry())
        self.settings.sync()
        if getattr(self, "_update_dialog", None) is not None:
            self._update_dialog.accept()
        feedback = getattr(self, "_calculation_feedback", None)
        if feedback is not None:
            feedback.reveal.stop()
            feedback.dismiss.stop()
            feedback.hide()
        from PySide6.QtWidgets import QApplication

        QApplication.instance().removeEventFilter(self._value_wheel_guard)
        self._settings_alignment_timer.stop()
        for panel in (self.audio_card, self.calibration_card):
            panel.removeEventFilter(self._settings_geometry)
        event.accept()
