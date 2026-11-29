"""Queue actions deliberately operate on instances, not the open project."""

from pathlib import Path
import time

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices, QColor
from PySide6.QtWidgets import QTableWidgetItem, QInputDialog, QMenu, QMessageBox

from . import training
from .training_queue import ACTIVE, FINISHED
from .workspace import Workspace, read_json


class QueueActions:
    def start_training(self):
        if not self.workspace or self.busy():
            return
        try:
            self.save_preferences()
            if self.workspace.plan_changed():
                raise ValueError(
                    "Apply the modified controls/plan before adding training."
                )
            if not self.workspace.training_ready():
                raise ValueError("Complete every planned capture first.")
            self.metadata_editor.emit_metadata()
            self.queue_controller.enqueue(self.workspace)
            author = self.workspace.project.user_metadata.get("modeled_by")
            if author:
                self.settings.setValue("last_model_author", author)
            self.queue_controller.preparing.ready.connect(self._new_queue_entry)
            self.navigate(4)
            self.training_status.setText("Preparing an independent training instance…")
            self.update_enabled()
        except Exception as error:
            self.notify_error(error)

    def _new_queue_entry(self, entry):
        self.selected_job_id = entry["id"]
        self.refresh_training()

    def run_queue(self):
        try:
            if self.queue_controller.enabled or self.queue_controller.active_id:
                self.queue_controller.pause_queue()
            else:
                self.queue_controller.start()
        except Exception as error:
            self.notify_error(error)
        if self.queue_controller.active_id:
            self.selected_job_id = self.queue_controller.active_id
        self.refresh_training()

    def pause_training(self):
        if self.selected_job_id:
            self.queue_controller.pause(self.selected_job_id)
            self.refresh_training()

    def stop_training(self):
        if self.selected_job_id:
            self.queue_controller.stop(self.selected_job_id)
            self.refresh_training()

    def resume_training(self):
        try:
            self.queue_controller.store.prepare_resume(
                self.selected_job_id,
            )
            self.queue_controller.start()
            self.refresh_training()
        except Exception as error:
            self.notify_error(error)

    def move_job(self, offset):
        if self.selected_job_id:
            self.queue_controller.store.move(self.selected_job_id, offset)
            self.refresh_training()

    def remove_job(self):
        identifier = self.selected_job_id
        store = self.queue_controller.store
        entry = store.get(identifier) if identifier else None
        if entry is None or self.queue_controller.preparing:
            return
        dialog = QMessageBox(self)
        dialog.setWindowTitle("Remove training job")
        dialog.setTextFormat(Qt.TextFormat.PlainText)
        dialog.setText(f"Remove {entry['name']} from the queue?")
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
        try:
            store.remove(identifier, delete_training_data=selected is delete)
        except Exception as error:
            self.notify_error(error)
        finally:
            if store.get(identifier) is None and self.selected_job_id == identifier:
                self.selected_job_id = None
            self.refresh_training()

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
            workspace = self.queue_controller.store.retrain(self.selected_job_id)
            self._attach(workspace, register_recent=False)
            self.navigate(3)
        except Exception as error:
            self.notify_error(error)

    def show_queue_context_menu(self, point):
        table = self.queue_table
        item = table.itemAt(point)
        if item is None:
            return
        entry_id = item.data(Qt.ItemDataRole.UserRole)
        entry = self.queue_controller.store.get(entry_id)
        if entry is None:
            return
        table.selectRow(item.row())
        menu = QMenu(table)
        rename = menu.addAction("Rename…")
        change = menu.addAction("Change total epochs…")
        # The live worker adopts new epoch targets at batch boundaries.
        # Keep the action available for running and starting jobs too.
        change.setEnabled(True)
        selected = menu.exec(table.viewport().mapToGlobal(point))
        if selected == rename:
            self.rename_queue_job(entry_id)
        elif selected == change:
            self.change_queue_total_epochs(entry_id)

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

    def change_queue_total_epochs(self, identifier):
        entry = self.queue_controller.store.get(identifier)
        if not entry:
            return
        job = Path(entry["job"])
        spec = read_json(job / "spec.json", {})
        progress = read_json(job / "progress.json", {})
        if not spec:
            self.notify_error("Training specifications are unavailable.")
            return
        current = int(spec["preferences"]["epochs"])
        completed = int(progress.get("completed_epoch") or 0)
        for member in range(int(spec["members"])):
            done = read_json(job / f"resume-{member}.json", {})
            completed = max(completed, int(done.get("completed_epoch") or 0))
        if entry["state"] in {
            "completed", "starting", "running", "scoring", "pausing", "stopping"
        }:
            # During an epoch, the worker has already started using its
            # optimizer state. Do not offer a target below that epoch.
            completed = max(completed, int(progress.get("epoch") or 0))
        value, accepted = QInputDialog.getInt(
            self, "Change total epochs",
            f"Total epochs (at least {max(1, completed)} already completed):",
            current, max(1, completed), 1000000, 1,
        )
        if accepted:
            try:
                self.queue_controller.store.set_total_epochs(identifier, value)
                self._queue_json_cache.clear()
                self.refresh_training()
            except Exception as error:
                self.notify_error(error)

    def select_queue_job(self):
        item = self.queue_table.item(self.queue_table.currentRow(), 0)
        if item:
            self.selected_job_id = item.data(Qt.ItemDataRole.UserRole)
            self._log_content = ""
            self.details.clear()
            self._log_reader = None
            self.refresh_training()

    def refresh_queue(self):
        entries = self.queue_controller.store.entries()
        live_jobs = {str(Path(entry["job"])) for entry in entries}
        self._queue_json_cache = {
            key: value
            for key, value in self._queue_json_cache.items()
            if str(Path(key).parent) in live_jobs
        }
        if not any(e["id"] == self.selected_job_id for e in entries):
            self.selected_job_id = self.queue_controller.active_id or (
                entries[-1]["id"] if entries else None
            )
        table = self.queue_table
        table.blockSignals(True)
        row_ids = tuple(entry["id"] for entry in entries)
        rebuild = row_ids != getattr(self, "_queue_row_ids", ())
        if rebuild:
            table.clearContents()
            table.setRowCount(len(entries))
            self._queue_row_ids = row_ids
        pending = 0
        selected = None
        for row, entry in enumerate(entries):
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
            spec = self._cached_job_json(entry["job"], "spec.json")
            captures = spec.get("static_captures") or []
            model_name = (
                captures[0].get("name", "")
                if captures
                else spec.get("model", {}).get("metadata", {}).get("name", "")
            )
            values = (
                model_name or "—",
                entry["name"],
                "A2 static" if entry["kind"] == "static" else "Parametric",
                state.replace("_", " ").title(),
                f"{progress.get('epoch', 0)} / {progress.get('epochs', '—')}",
                " / ".join(
                    "—" if metric is None else f"{metric:.5f}"
                    for metric in (validation_esr, train_esr)
                ),
                time.strftime("%d/%m %H:%M", time.localtime(entry["created_at"])),
            )
            for column, value in enumerate(values):
                item = table.item(row, column)
                if item is None:
                    item = QTableWidgetItem()
                    table.setItem(row, column, item)
                if item.text() != value:
                    item.setText(value)
                item.setData(Qt.ItemDataRole.UserRole, entry["id"])
                tooltip = f"{entry['project']}\n{entry['job']}"
                if item.toolTip() != tooltip:
                    item.setToolTip(tooltip)
                colors = {
                    "running": "#00ff00",
                    "completed": "#00ffff",
                    "paused": "#92979d",
                    "stopped": "#ff0000",
                    "queued": "#f0f0f0",
                    "pending": "#f0f0f0",
                }
                item.setForeground(QColor(colors.get(state, "#f0f0f0")))
            if entry["id"] == self.selected_job_id:
                selected = entry
                if table.currentRow() != row:
                    table.selectRow(row)
        table.blockSignals(False)
        # Do not auto-fit columns on polling or selection: even for idle queues
        # it forces synchronous O(rows * columns) measurements every 600 ms.
        self.job = Path(selected["job"]) if selected else None
        self.process = (
            self.queue_controller.process
            if selected and selected["id"] == self.queue_controller.active_id
            else None
        )
        if selected and getattr(self, "_resume_entry_id", None) != selected["id"]:
            spec = self._cached_job_json(self.job, "spec.json")
            self.resume_batch_size.setValue(
                spec.get("preferences", {}).get("batch_size", 16)
            )
            self.resume_device.setCurrentIndex(
                max(
                    0,
                    self.resume_device.findData(
                        spec.get("preferences", {}).get("device", "auto")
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
        if active_id and (
            not self.selected_job_id or self.selected_job_id == previous_active
        ):
            self.selected_job_id = active_id
        self._last_active_id = active_id
        selected = self.refresh_queue()
        if selected:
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
        self.export_status.setVisible(bool(self.export_status.text()))
        active, present = self.busy(), self.workspace is not None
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
        self.load_capture_button.setEnabled(
            present and not active and not preparing_here and self.capture_table.currentRow() >= 0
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
            "Preparing training…" if preparing else "Train · add to queue"
        )
        entry = (
            self.queue_controller.store.get(self.selected_job_id)
            if self.selected_job_id
            else None
        )
        state = entry["state"] if entry else None
        running = bool(entry and entry["id"] == self.queue_controller.active_id)
        self.queue_start_button.setEnabled(
            bool(self.queue_controller.active_id)
            or any(
                e["state"] == "queued" for e in self.queue_controller.store.entries()
            )
            or bool(self.queue_controller.paused_queue_id)
        )
        pausing_queue = bool(
            self.queue_controller.active_id
            and not self.queue_controller.enabled
            and self.queue_controller.paused_queue_id
        )
        self.queue_start_button.setText(
            "Pausing queue…"
            if pausing_queue
            else (
                "Pause queue"
                if self.queue_controller.enabled or self.queue_controller.active_id
                else "Start queue"
            )
        )
        if pausing_queue:
            self.queue_start_button.setEnabled(False)
        self.pause_button.setEnabled(
            state == "queued" or running and state not in ("pausing", "stopping")
        )
        self.stop_button.setEnabled(
            state == "queued" or running and state != "stopping"
        )
        exporting = getattr(self, "export_worker", None) is not None
        from .recovery import is_blocked

        recovery_blocked = bool(
            self.job
            and (
                is_blocked(self.job / "spec.json")
                or is_blocked(self.job / "progress.json")
                or training.job_progress(self.job).get("recovery_required")
            )
        )
        spec_for_resume = (
            read_json(self.job / "spec.json", {}, tolerate_corrupt=True)
            if self.job else {}
        )
        progress_for_resume = training.job_progress(self.job) if self.job else {}
        extended_completed = (
            state == "completed"
            and bool(spec_for_resume)
            and int(spec_for_resume["preferences"]["epochs"])
            > max(
                [int(read_json(self.job / f"resume-{member}.json", {}).get("completed_epoch") or 0)
                 for member in range(int(spec_for_resume.get("members", 1)))]
                + [int(progress_for_resume.get("completed_epoch") or 0)]
            )
        )
        resumable = (
            not recovery_blocked
            and (state in FINISHED - {"completed", "needs_captures"} or extended_completed)
            and not running
            and not exporting
        )
        self.resume_button.setText("Retry" if state == "failed" else "Resume")
        self.resume_button.setEnabled(resumable)
        self.retrain_button.setEnabled(
            state in FINISHED and not running and not active and not preparing
        )
        self.resume_batch_size.setEnabled(resumable)
        self.resume_device.setEnabled(resumable)
        self.resume_options_widget.hide()
        self.remove_job_button.setEnabled(
            bool(entry) and state not in ACTIVE and not self.queue_controller.preparing
        )
        self.job_up.setEnabled(bool(entry))
        self.job_down.setEnabled(bool(entry))
        self.capture_round_button.setEnabled(state == "needs_captures" and not active)
        self.capture_round_button.setVisible(state == "needs_captures")
        self.models_button.setEnabled(bool(entry))
        spec = (
            read_json(self.job / "spec.json", {}, tolerate_corrupt=True)
            if self.job
            else {}
        )
        extension = training.intermediate_export_extension(spec) if spec else ".nam"
        self.export_best_button.setText(
            "Export best PNAM" if extension == ".pnam" else "Export best NAM"
        )
        request = read_json(self.job / "export-request.json", {}) if self.job else {}
        result = read_json(self.job / "export-result.json", {}) if self.job else {}
        self.export_best_button.setEnabled(
            (running or state in FINISHED)
            and training.job_progress(self.job).get("best_esr") is not None
            and not exporting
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
            if self.queue_controller.active_id:
                self.queue_controller.pause(self.queue_controller.active_id)
            if self.worker:
                self.cancel_capture()
            event.ignore()
            return
        if self.workspace:
            self.workspace.save()
        self.close_audio()
        self.timer.stop()
        self.queue_seconds_timer.stop()
        self.settings.setValue("window_geometry", self.saveGeometry())
        self.settings.sync()
        if getattr(self, "_update_dialog", None) is not None:
            self._update_dialog.accept()
        event.accept()
