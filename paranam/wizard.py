"""Seven-screen desktop workflow; audio and training never block the UI thread."""

from __future__ import annotations

import json
from copy import copy, deepcopy
from html import escape
import math
import re
import shutil
import stat
import sys
import time
from pathlib import Path

from .numeric import DecimalSpinBox as QDoubleSpinBox

from PySide6.QtCore import (
    Qt,
    QProcess,
    QProcessEnvironment,
    QSettings,
    QSignalBlocker,
    QTimer,
    QStandardPaths,
    QUrl,
    QSize,
    Signal,
)
from PySide6.QtGui import QDesktopServices, QColor, QTextCursor, QIcon
from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QFrame,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QLabel,
    QPushButton,
    QListWidget,
    QListWidgetItem,
    QStackedWidget,
    QScrollArea,
    QComboBox,
    QSpinBox,
    QCheckBox,
    QFormLayout,
    QFileDialog,
    QInputDialog,
    QLineEdit,
    QMessageBox,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
    QAbstractItemView,
    QAbstractButton,
    QProgressBar,
    QPlainTextEdit,
    QToolButton,
    QTabWidget,
    QSizePolicy,
)

from nam._training_defaults import (
    DEFAULT_WEIGHT_DECAY, DEFAULT_WAVEFORM_LOSS_SCALE, WAVEFORM_LOSS_SCALE_RANGE,
)
from nam.capture.audio import (
    AudioDeviceError, CoreAudioDevicePair, SounddeviceRecorder,
    VERIFIED_TIMESTAMP_NOTICE, device_indices, device_names, list_devices,
)
from nam.capture.export import update_data_json
from nam.capture.gui.workers import CancelToken, SessionWorker
from nam.capture.params import (
    KnobSpec, SwitchSpec, capture_recommendations, validate_knobs,
    capture_grid_limits, capture_count_maxima,
)
from nam.capture.planner import corner_capture_count, rule_capture_limits
from nam.capture.project import (
    PROJECT_FILENAME, AudioSettingsModel, CaptureProject, atomic_write_json, save_project,
)
from nam.capture.session import CaptureSession, timebase_problem
from .fast_cpu_options import CLOUD_TRAINING_DEVICES, NATIVE_TRAINING_DEVICES, MAC_VULKAN_DEVICES, VULKAN_TRAINING_DEVICES
from .workspace import Workspace, control_from_dict, read_json
from .value_format import format_knob_value
from .plan_rules_ui import PlanRuleDialog, describe_rule
from .busy_overlay import foreground_operation, run_calculation
from .project_files import change_project
from .widgets import (
    THEME,
    ControlScene,
    PlanControlScene,
    MetadataEditor,
    ValueWheelGuard,
    load_font,
)
from . import training
from . import __version__
from .audio_devices import capabilities
from .calibration import OutputLevelEdit, LevelCalibrationDialog, gain_from_dbfs
from .return_inputs_ui import ReturnInputsActions
from .send_outputs_ui import SendOutputsActions
from .settings_layout import SettingsLayoutActions
from .signals import asset_path
from .queue_ui import QueueActions
from .play_ui import PlayActions, HorizontalLevelMeter
from .model_editor_ui import EditorActions
from .settings_audio import SettingsAudioActions, AudioDeviceEvents
from .recovery_ui import RecoveryActions
from .updates import UpdateActions
from .queue_controller import QueueController
from .ui_preferences import UIPreferences
from .ui_widgets import (
    CaptureTable, PreserveSelectionTextDelegate, RecentProjectDelegate, navigation_icon,
    SwitchInputOverlay, SwitchPositionDelegate, SwitchPositionsList, _DisabledButtonTestClick,
)

RECENT_PROJECT_LIMIT = 100


def label(text, style=None):
    widget = QLabel(text)
    widget.setWordWrap(True)
    if style:
        widget.setObjectName(style)
    return widget


def button(text, callback, primary=False):
    widget = QPushButton(text.replace("&", "&&"))
    if primary:
        widget.setObjectName("primary")
    widget.clicked.connect(callback)
    return widget


def card(title):
    frame = QFrame()
    frame.setObjectName("card")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(22, 20, 22, 20)
    layout.setSpacing(14)
    layout.addWidget(label(title, "section"))
    return frame, layout


def duration(seconds):
    if seconds is None:
        return "Estimating…"
    minutes, seconds = divmod(max(0, int(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return (
        f"{hours}h {minutes:02d}m {seconds:02d}s"
        if hours
        else f"{minutes:02d}:{seconds:02d}"
    )


class AudioInterfaceCombo(QComboBox):
    """Keep the existing interface API while selecting a separate Core Audio output."""

    def __init__(self, output_combo, parent=None):
        super().__init__(parent)
        self.output_combo = output_combo

    def raw_device(self):
        return super().currentData()

    def currentData(self, role=Qt.ItemDataRole.UserRole):
        raw = super().currentData(role)
        if role != Qt.ItemDataRole.UserRole or raw is None or raw.host_api != "Core Audio":
            return raw
        output = self.output_combo.currentData()
        if output is None:
            return None
        return raw if raw.index == output.index else CoreAudioDevicePair(raw, output)


from .training_presets import TrainingPresets


class WizardWindow(
    TrainingPresets,
    UIPreferences,
    ReturnInputsActions,
    SendOutputsActions,
    SettingsLayoutActions,
    QueueActions,
    PlayActions,
    EditorActions,
    SettingsAudioActions,
    RecoveryActions,
    UpdateActions,
    QMainWindow,
):
    capture_stage = Signal(str)
    capture_stream_failed = Signal(object, object)
    route_levels = Signal(float, float, float, float)

    def __init__(self):
        super().__init__()
        self._value_wheel_guard = ValueWheelGuard(self)
        QApplication.instance().installEventFilter(self._value_wheel_guard)
        load_font()
        self.setWindowTitle("ParaNAM Trainer")
        self.setStyleSheet(
            THEME.replace(
                "CHECKMARK_URL", asset_path("checkmark.svg").as_posix()
            ).replace("ASSET_ROOT", asset_path("checkmark.svg").parent.as_posix())
        )
        self.resize(1260, 840)
        self.setMinimumSize(1000, 700)
        self.settings = QSettings("DLC86", "ParaNAM Trainer")
        geometry = self.settings.value("window_geometry")
        if geometry:
            self.restoreGeometry(geometry)
        import os

        default_queue = (
            Path(
                QStandardPaths.writableLocation(
                    QStandardPaths.StandardLocation.AppLocalDataLocation
                )
            )
            / "training-queue"
        )
        if self.settings.format() == type(self.settings).Format.IniFormat:
            default_queue = Path(self.settings.fileName()).parent / "training-queue"
        queue_root = Path(os.environ.get("PARANAM_QUEUE_ROOT", str(default_queue)))
        self.queue_controller = QueueController(queue_root, self)
        self.selected_job_id = None
        self.workspace = None
        self.session = None
        self._capture_recorder = SounddeviceRecorder()
        self._audio_hold_key = None
        self._audio_disabled = False
        self._send_dbu_reference = None
        self._send_voltage_reference = None
        self.worker = None
        self._pending_capture_metadata = None
        self.cancel_token = None
        self.process = None
        self.job = None
        self._loading = False
        self._close_after_pause = False
        self._log_content = ""
        self._devices = []
        self.settings_audio_worker = None
        self._audio_devices_dirty = False
        self._capture_entries = []
        self._static_edit_id = None
        self._capture_table_kind = None
        self._capture_row_keys = ()
        self._queue_row_ids = ()
        self._queue_selected_row = None
        self._queue_json_cache = {}
        self._play_model_options_loaded = False
        self._queue_columns_autosized = False
        self._build()
        self.queue_controller.changed.connect(self.refresh_training)
        self.queue_controller.failed.connect(self.notify_error)
        self._refresh_recent()
        self._restoring_setup = True
        self.refresh_devices()
        self.restore_startup_setup()
        self._restoring_setup = False
        self.capture_stage.connect(self.capture_status.setText)
        self.capture_stream_failed.connect(self._capture_audio_hold_failed)
        self.route_levels.connect(self._route_metered)
        from .queue_clock import ElapsedClock

        self._elapsed_clock = ElapsedClock()
        self.queue_seconds_timer = QTimer(self)
        self.queue_seconds_timer.setSingleShot(True)
        self.queue_seconds_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.queue_seconds_timer.timeout.connect(self._tick_queue_seconds)
        self.timer = QTimer(self)
        self.timer.setInterval(600)
        self.timer.timeout.connect(self.refresh_training)
        self.timer.start()
        if sys.platform == "win32":
            self._audio_device_events = AudioDeviceEvents(
                self._settings_device_changed, self.winId()
            )
            QApplication.instance().installNativeEventFilter(self._audio_device_events)
        self.device_timer = QTimer(self)
        self.device_timer.setInterval(3000)
        self.device_timer.timeout.connect(
            lambda: self._reconnect_device() if self.isVisible() else None
        )
        self.device_timer.start()
        self._mono_warning = None
        self._mono_timer = QTimer(self)
        self._mono_timer.setInterval(3000)
        self._mono_timer.timeout.connect(self._check_system_mono)
        self._mono_timer.start()
        self.navigate(0)
        self.setup_updates()

    def _build(self):
        central = QWidget(self)
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        sidebar = QFrame(central)
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(228)
        rail = QVBoxLayout(sidebar)
        rail.setContentsMargins(20, 30, 18, 24)
        brand = QHBoxLayout()
        brand.setSpacing(10)
        self.shop_button = QToolButton()
        self.shop_button.setObjectName("brandLink")
        self.shop_button.setIcon(QIcon(str(asset_path("TTSLogo.png"))))
        self.shop_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.shop_button.setToolTip("Visit The Tone Scientist shop")
        self.shop_button.setAccessibleName("The Tone Scientist shop")
        self.shop_button.clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl("https://shop.thetonescientist.com"))
        )
        self.brand_title = label("PNAM\nTrainer", "brand")
        self.version_label = label(f"VERSION {__version__}", "eyebrow")
        self.version_label.setObjectName("version")
        self.brand_title.setParent(sidebar)
        self.version_label.setParent(sidebar)
        brand_text = QVBoxLayout()
        brand_text.setSpacing(4)
        brand_text.addWidget(self.brand_title)
        version_row = QHBoxLayout()
        version_row.setContentsMargins(0, 0, 0, 0)
        version_row.setSpacing(5)
        version_row.addWidget(self.version_label)
        self.update_led = QToolButton()
        self.update_led.setText("●")
        self.update_led.setFixedSize(15, 18)
        self.update_led.setCursor(Qt.CursorShape.PointingHandCursor)
        self.update_led.setAccessibleName("New ParaNAM version available")
        self.update_led.hide()
        version_row.addWidget(self.update_led)
        version_row.addStretch()
        brand_text.addLayout(version_row)
        self.brand_title.ensurePolished()
        self.version_label.ensurePolished()
        logo_height = (
            self.brand_title.sizeHint().height()
            + self.version_label.sizeHint().height()
            + 4
        )
        self.shop_button.setIconSize(QSize(logo_height, logo_height))
        self.shop_button.setFixedSize(logo_height, logo_height)
        brand.addWidget(self.shop_button)
        brand.addLayout(brand_text, 1)
        rail.addLayout(brand)
        rail.addSpacing(38)
        self.steps = []
        for index, text in enumerate(
            (
                "Projects",
                "Plan",
                "Capture",
                "Train",
                "Queue",
                "Compare",
            )
        ):
            step = button(f" {text}", lambda checked=False, i=index: self.navigate(i))
            step.setObjectName("step")
            step.setIcon(navigation_icon(index))
            step.setIconSize(QSize(24, 24))
            step.setCheckable(True)
            rail.addWidget(step)
            self.steps.append(step)
        rail.addStretch()
        self.editor_button = button(" Editor", lambda: self.navigate(7))
        self.editor_button.setObjectName("step")
        self.editor_button.setIcon(navigation_icon(8))
        self.editor_button.setIconSize(QSize(24, 24))
        self.editor_button.setCheckable(True)
        rail.addWidget(self.editor_button)
        self.settings_button = button(" Settings", lambda: self.navigate(6))
        self.settings_button.setObjectName("step")
        self.settings_button.setIcon(navigation_icon(6))
        self.settings_button.setIconSize(QSize(24, 24))
        self.settings_button.setCheckable(True)
        rail.addWidget(self.settings_button)
        # Preserve Settings at page 6 for existing workflows; Editor is page
        # 7 despite appearing immediately above Settings in the sidebar.
        self.steps.append(self.settings_button)
        self.steps.append(self.editor_button)
        root.addWidget(sidebar)
        right = QWidget()
        content = QVBoxLayout(right)
        # Keep the header/footer rules flush with their panels. The page body
        # supplies its own padding so no layout gap offsets either rule.
        content.setContentsMargins(0, 24, 0, 22)
        content.setSpacing(0)
        self.project_label = label("No project open", "muted")
        self.project_label.setTextFormat(Qt.TextFormat.RichText)
        # Group each separator with its bar. Without this grouping, the
        # global 18px spacing adds extra vertical rows and steals height
        # from the resizable Capture table at common window sizes.
        self.header_bar = QVBoxLayout()
        self.header_bar.setContentsMargins(0, 0, 0, 0)
        self.header_bar.setSpacing(6)
        self.header_label_row = QHBoxLayout()
        self.header_label_row.setContentsMargins(30, 0, 30, 0)
        self.header_label_row.addWidget(self.project_label)
        self.header_bar.addLayout(self.header_label_row)
        self.header_divider = QFrame()
        self.header_divider.setObjectName("contentDivider")
        self.header_divider.setFixedHeight(1)
        self.header_divider.setStyleSheet("border: none; background-color: #333333;")
        self.header_bar.addWidget(self.header_divider)
        content.addLayout(self.header_bar)
        self.build_recovery_notice(content)
        self.recovery_notice.layout().setContentsMargins(30, 18, 30, 0)
        self.pages = QStackedWidget()
        self.page_contents = []
        for index, builder in enumerate(
            (
                self._welcome,
                self._controls,
                self._capture,
                self._training,
                self._queue,
                self._play,
                self._settings,
                self._editor,
            )
        ):
            page = QWidget()
            layout = QVBoxLayout(page)
            layout.setContentsMargins(0, 0, 10, 0)
            layout.setSpacing(20)
            builder(layout)
            for field_type in (QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox):
                for field in page.findChildren(field_type):
                    field.setMaximumWidth(
                        min(
                            field.maximumWidth(),
                            560 if field_type in (QComboBox, QLineEdit) else 260,
                        )
                    )
            if index not in (0, 2, 4, 5):
                layout.addStretch()
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
            scroll.setWidget(page)
            self.pages.addWidget(scroll)
            self.page_contents.append(page)
        self.page_body = QHBoxLayout()
        self.page_body.setContentsMargins(30, 18, 30, 18)
        self.page_body.addWidget(self.pages)
        content.addLayout(self.page_body, 1)
        self.footer_bar = QVBoxLayout()
        self.footer_bar.setContentsMargins(0, 0, 0, 0)
        self.footer_bar.setSpacing(6)
        self.footer_divider = QFrame()
        self.footer_divider.setObjectName("contentDivider")
        self.footer_divider.setFixedHeight(1)
        self.footer_divider.setStyleSheet("border: none; background-color: #333333;")
        self.footer_bar.addWidget(self.footer_divider)
        footer = QHBoxLayout()
        footer.setContentsMargins(30, 0, 30, 0)
        self.back_button = button("← Back", self.back)
        self.back_button.setFixedWidth(100)
        self.footer_note = label("Settings are saved as you work.", "muted")
        self.next_button = button("Next →", self.next, True)
        footer.addWidget(self.back_button)
        footer.addWidget(self.footer_note, 1)
        footer.addWidget(self.play_transport_bar)
        self.play_transport_bar.hide()
        footer.addStretch(1)
        footer.addWidget(self.next_button)
        footer.addWidget(self.train_button, 0, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.footer_bar.addLayout(footer)
        content.addLayout(self.footer_bar)
        root.addWidget(right, 1)
        self.setCentralWidget(central)

    def _welcome(self, layout):
        layout.addWidget(label("YOUR RIG. YOUR SOUND.", "eyebrow"))
        layout.addWidget(label("Make your next model.", "title"))
        layout.addWidget(
            label(
                "Start a project, connect your interface, and follow the guided capture steps.",
                "muted",
            )
        )
        projects, box = card("Your projects")
        row = QHBoxLayout()
        self.new_button = button("+ New project", self.new_project, True)
        self.open_button = button("Open project…", self.open_project_dialog)
        row.addWidget(self.new_button)
        row.addWidget(self.open_button)
        row.addStretch()
        self.open_project_folder_button = button(
            "Open project folder", self.open_selected_project_folder
        )
        self.open_project_folder_button.setEnabled(False)
        row.addWidget(self.open_project_folder_button)
        self.rename_project_button = button("Rename", self.rename_selected_project)
        self.duplicate_project_button = button("Duplicate", self.duplicate_selected_project)
        for action in (self.rename_project_button, self.duplicate_project_button):
            action.setEnabled(False)
            row.addWidget(action)
        self.delete_project_button = button("Delete", self.delete_selected_project)
        self.delete_project_button.setEnabled(False)
        row.addWidget(self.delete_project_button)
        self.clear_project_cache_button = button("Clear cache", self.clear_selected_project_cache)
        self.clear_project_cache_button.setEnabled(False)
        row.addWidget(self.clear_project_cache_button)
        box.addLayout(row)
        import_row = QHBoxLayout()
        self.import_dataset_button = button("Import dataset JSON…", self.import_dataset)
        import_row.addWidget(self.import_dataset_button)
        import_row.addWidget(label("Use captures rendered by a circuit simulator or another tool.", "muted"))
        import_row.addStretch()
        box.addLayout(import_row)
        self.recent = QListWidget()
        self.recent.setItemDelegate(RecentProjectDelegate(self.recent))
        self.recent.setMinimumHeight(320)
        self.recent.itemSelectionChanged.connect(self._update_project_actions)
        self.recent.itemDoubleClicked.connect(
            lambda item: self.open_project(Path(item.data(Qt.ItemDataRole.UserRole)))
        )
        box.addWidget(self.recent)
        layout.addWidget(projects)

    def _update_project_actions(self):
        selected = self.recent.currentItem() is not None
        self.open_project_folder_button.setEnabled(selected)
        self.delete_project_button.setEnabled(selected)
        self.rename_project_button.setEnabled(selected)
        self.duplicate_project_button.setEnabled(selected)
        self.clear_project_cache_button.setEnabled(selected)

    def clear_selected_project_cache(self):
        item = self.recent.currentItem()
        if item is None:
            return
        if self.busy() or self.queue_controller.preparing or getattr(self, "export_worker", None):
            self.notify_error("Wait for the current capture, job preparation or export to finish.")
            return
        try:
            project = Path(item.data(Qt.ItemDataRole.UserRole)).resolve()
            store = self.queue_controller.store
            removed = run_calculation(self, lambda: store.clear_cache(project))
            instances = project / "training" / "queue-data" / "instances"
            if (
                self.workspace
                and self.workspace.directory.is_relative_to(instances)
                and not (self.workspace.directory / "capture_project.json").is_file()
            ):
                self._attach(run_calculation(self, lambda: Workspace(project)))
            QMessageBox.information(
                self, "Clear cache", f"Removed {removed} unused files. Exported models were kept."
            )
        except Exception as error:
            self.notify_error(error)

    def rename_selected_project(self):
        self._change_selected_project(duplicate=False)

    def duplicate_selected_project(self):
        self._change_selected_project(duplicate=True)

    def _change_selected_project(self, *, duplicate):
        item = self.recent.currentItem()
        if item is None or self.busy():
            return
        path = Path(item.data(Qt.ItemDataRole.UserRole))
        name = item.text().splitlines()[0]
        if not duplicate:
            name, accepted = QInputDialog.getText(
                self, "Rename project", "Project and folder name:", text=name
            )
            if not accepted:
                return
            name = name.strip()
        if self.busy():
            return
        source = path.resolve()
        if self.queue_controller.preparing or any(
            entry["state"] in {"starting", "running", "scoring", "pausing", "stopping"}
            and (Path(entry["project"]).resolve() == source
                 or Path(entry["job"]).resolve().is_relative_to(source))
            for entry in self.queue_controller.store.entries()
        ):
            self.notify_error("Wait for active training or preparation before changing this project.")
            return
        if getattr(self, "export_worker", None) is not None:
            self.notify_error("Wait for the current model export to finish.")
            return
        try:
            with foreground_operation(self):
                current = self.workspace and self.workspace.directory == source
                store = self.queue_controller.store
                target = run_calculation(
                    self, lambda: change_project(path, name, duplicate=duplicate, queue_store=store)
                )
                paths = self.settings.value("recent", []) or []
                paths = [paths] if isinstance(paths, str) else paths
                if not duplicate:
                    paths = [p for p in paths if Path(p).resolve() != source]
                self.settings.setValue("recent", [str(target), *paths][:RECENT_PROJECT_LIMIT])
                if current and not duplicate:
                    self._attach(run_calculation(self, lambda: Workspace(target)))
                else:
                    self._refresh_recent()
                self.recent.setCurrentRow(0)
            self.refresh_training()
        except Exception as error:
            self.notify_error(error)

    def delete_selected_project(self):
        item = self.recent.currentItem()
        if item is None:
            return
        project_path = Path(item.data(Qt.ItemDataRole.UserRole))
        name = item.text().splitlines()[0]
        dialog = QMessageBox(self)
        dialog.setIcon(QMessageBox.Icon.Warning)
        dialog.setWindowTitle("Delete project")
        dialog.setText(f"Remove '{name}' from the Projects list?")
        dialog.setInformativeText(
            f"{project_path}\n\nProject files will be kept unless you select the option below."
        )
        delete_files = QCheckBox(
            "Also delete the project folder and all its contents", dialog
        )
        delete_files.setChecked(False)  # Must be unchecked on every opening.
        dialog.setCheckBox(delete_files)
        confirm = dialog.addButton("Delete", QMessageBox.ButtonRole.DestructiveRole)
        dialog.addButton(QMessageBox.StandardButton.Cancel)
        dialog.setDefaultButton(QMessageBox.StandardButton.Cancel)
        dialog.exec()
        if dialog.clickedButton() is not confirm:
            return

        if delete_files.isChecked():
            manifest = project_path / PROJECT_FILENAME
            try:
                # lstat distinguishes a missing file from denied access and
                # keeps a symlink from identifying an unrelated folder as a project.
                if not stat.S_ISDIR(project_path.lstat().st_mode):
                    self.notify_error(f"The project path is not a regular folder: {project_path}")
                    return
                if not stat.S_ISREG(manifest.lstat().st_mode):
                    self.notify_error(f"The project file is not a regular file: {manifest}")
                    return
                target = project_path.resolve()
            except FileNotFoundError:
                self.notify_error(
                    f"The folder or {PROJECT_FILENAME} is missing: {project_path}\n\n"
                    "To remove the entry only, leave the deletion checkbox unchecked."
                )
                return
            except OSError as error:
                self.notify_error(f"Could not inspect the project folder: {error}")
                return
            if self.workspace and self.workspace.directory.resolve() == target:
                self.notify_error(
                    "Open another project before deleting the currently open folder."
                )
                return
            unfinished = {
                "queued", "starting", "running", "scoring", "pausing",
                "stopping", "paused", "interrupted", "needs_captures",
            }
            if any(
                Path(entry.get("project", "")).resolve() == target
                and entry.get("state") in unfinished
                for entry in self.queue_controller.store.entries()
            ):
                self.notify_error(
                    "This project has unfinished training jobs. Stop or remove "
                    "them from Queue before deleting its folder."
                )
                return
            try:
                shutil.rmtree(project_path)
            except OSError as error:
                self.notify_error(f"Could not delete the project folder: {error}")
                return

        recent = self.settings.value("recent", [])
        if isinstance(recent, str):
            recent = [recent]
        self.settings.setValue(
            "recent",
            [
                path for path in recent
                if Path(path).resolve() != project_path.resolve()
            ],
        )
        self._refresh_recent()

    def open_selected_project_folder(self):
        item = self.recent.currentItem()
        if item:
            QDesktopServices.openUrl(
                QUrl.fromLocalFile(
                    str(Path(item.data(Qt.ItemDataRole.UserRole)).resolve())
                )
            )

    def _settings(self, layout):
        layout.addWidget(label("Settings", "title"))
        layout.addWidget(
            label("Audio routing and calibration are shared by every project.", "muted")
        )
        self.audio_card, box = card("Connect your audio interface")
        form = self._settings_form()
        self._interface_form = form
        self.output_device = QComboBox()
        self.device = AudioInterfaceCombo(self.output_device)
        device_row = QHBoxLayout()
        device_row.setSpacing(12)
        device_row.addWidget(self.device, 0, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.asio_settings_button = self._small_audio_button("Settings", self.open_asio_settings)
        self.asio_settings_button.setVisible(False)
        self.refresh_audio_button = self._small_audio_button("Refresh", self.refresh_devices)
        device_row.addWidget(self.asio_settings_button, 0, Qt.AlignmentFlag.AlignVCenter)
        device_row.addWidget(self.refresh_audio_button, 0, Qt.AlignmentFlag.AlignVCenter)
        device_row.addStretch(1)
        form.addRow("Interface", device_row)
        self._interface_label = form.labelForField(device_row)
        form.addRow("Output device", self.output_device)
        self.output_device.setToolTip(
            "Core Audio: select the output endpoint independently. "
            "Use the same sample rate and a stable common clock for captures."
        )
        form.setRowVisible(self.output_device, False)
        self.output_channel, self.input_channel, self.loop_output, self.loop_input = [
            QComboBox() for _ in range(4)
        ]
        for spin in (
            self.output_channel,
            self.input_channel,
            self.loop_output,
            self.loop_input,
        ):
            spin.addItem("None", None)
            spin.addItem("Channel name unavailable", 1)
            spin.addItem("Channel name unavailable", 2)
            spin.setCurrentIndex(spin.findData(1))
        self.loop_output.setCurrentIndex(self.loop_output.findData(2))
        self.loop_input.setCurrentIndex(self.loop_input.findData(2))
        box.addLayout(form)
        form = self._settings_form()
        self._send_routing_form = form
        self._send_outputs, self._send_rows = [], []
        self._send_rows_key = None
        form.addRow("Send 1 (Main)", self.output_channel)
        self.add_output_button = button("Add output", self.add_send_output)
        form.addRow("", self.add_output_button)
        box.addLayout(form)
        form = self._settings_form()
        form.addRow("Return 1 (Main)", self.input_channel)
        self._audio_routing_form = form
        self._capture_inputs = []
        self._return_rows = []
        self._return_rows_key = None
        self.add_input_button = button("Add input", self.add_return_input)
        form.addRow("", self.add_input_button)
        self.instrument_input, self.monitor_left, self.monitor_right = [
            QComboBox() for _ in range(3)
        ]
        for combo in (self.instrument_input, self.monitor_left, self.monitor_right):
            combo.addItem("None", None)
        box.addLayout(form)
        grid = QGridLayout()
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)
        grid.setHorizontalSpacing(12)
        self._routing_left_labels = [label(text) for text in ("Instrument input", "Buffer size", "Loopback send")]
        self._routing_right_labels = [label(text) for text in ("Monitor out L", "Monitor out R", "Loopback return")]
        grid.addWidget(self._routing_left_labels[0], 0, 0)
        grid.addWidget(self.instrument_input, 0, 1)
        grid.addWidget(self._routing_right_labels[0], 0, 2)
        grid.addWidget(self.monitor_left, 0, 3)
        grid.addWidget(self._routing_right_labels[1], 1, 2)
        grid.addWidget(self.monitor_right, 1, 3)
        self.loop_enabled = QCheckBox(
            "Use a separate clean loopback for precise alignment"
        )
        self.loop_enabled.setChecked(True)
        grid.addWidget(self.loop_enabled, 2, 0, 1, 4)
        grid.addWidget(self._routing_left_labels[2], 3, 0)
        grid.addWidget(self.loop_output, 3, 1)
        grid.addWidget(self._routing_right_labels[2], 3, 2)
        grid.addWidget(self.loop_input, 3, 3)
        self.buffer = QComboBox()
        self.buffer.addItem("Driver managed", 0)
        grid.addWidget(self._routing_left_labels[1], 1, 0)
        grid.addWidget(self.buffer, 1, 1)
        self._additional_audio_grid = grid
        box.addLayout(grid)
        row = QHBoxLayout()
        self.route_button = button("Test connection", self.test_route)
        self.route_button.setFixedSize(150, 40)
        self.route_button.setStyleSheet("QPushButton { min-width: 150px; max-width: 150px; min-height: 40px; max-height: 40px; padding: 0; }")
        self.route_status = label(
            "Live input meters. Test connection sends a 1 kHz sine to all configured Sends and Loopback.",
            "muted",
        )
        row.addWidget(self.route_button)
        self.route_meter_panel = QWidget()
        self.route_meter_panel.setStyleSheet("QWidget { background: transparent; }")
        meters = QGridLayout(self.route_meter_panel)
        self._route_meter_grid = meters
        self._extra_input_meter_widgets = []
        self._extra_input_meters = {}
        self._extra_input_meter_key = None
        meters.setContentsMargins(0, 0, 0, 0)
        meters.setHorizontalSpacing(12)
        meters.setVerticalSpacing(3)
        meters.setColumnStretch(1, 1)
        for index, name in enumerate(
            ("send", "return", "loopback_send", "loopback_return")
        ):
            title = label({"send": "Send 1", "return": "Return 1"}.get(name, name.replace("_", " ").title()))
            setattr(self, f"route_{name}_title", title)
            title.setAlignment(Qt.AlignmentFlag.AlignVCenter)
            meter = HorizontalLevelMeter()
            peak = label("−∞ dBFS")
            peak.setAlignment(Qt.AlignmentFlag.AlignRight)
            peak.setMinimumWidth(82)
            meters.addWidget(title, index, 0)
            meters.addWidget(meter, index, 1)
            meters.addWidget(peak, index, 2)
            setattr(self, f"route_{name}_meter", meter)
            setattr(self, f"route_{name}_peak", peak)
        row.addWidget(self.route_meter_panel, 1)
        box.addLayout(row)
        box.addWidget(self.route_status)
        self.audio_hint = label(
            "Tone3000 standard sweep and the fixed repository validation signal are bundled offline.\n"
            "Use your interface's normal driver; no Python, Anaconda or CUDA toolkit is required.",
            "muted",
        )
        box.addWidget(self.audio_hint)
        layout.addWidget(self.audio_card)
        self.calibration_card, box = card("Level calibration · optional")
        self.input_calibration, self.output_calibration = QCheckBox(
            "Send 1 level at 0 dBFS"
        ), QCheckBox("Return 1 level at 0 dBFS")
        self.input_dbu, self.output_dbu = QDoubleSpinBox(), QDoubleSpinBox()
        send_form, return_form = self._settings_form(), self._settings_form()
        self._send_calibration_form = send_form
        self._return_calibration_form = return_form
        for checkbox, spin in (
            (self.input_calibration, self.input_dbu),
            (self.output_calibration, self.output_dbu),
        ):
            spin.setRange(-200, 200)
            spin.setDecimals(3)
            spin.setValue(12)
            spin.setSuffix(" dBu")
            (send_form if checkbox is self.input_calibration else return_form).addRow(checkbox, spin)
            save = (
                self.save_send_calibration
                if checkbox is self.input_calibration else self.save_calibration
            )
            checkbox.toggled.connect(save)
            spin.valueChanged.connect(save)
        self.capture_level = OutputLevelEdit(0.0)
        self.capture_level.setMaximumWidth(260)
        self.instrument_calibration = QCheckBox("Instrument input at 0 dBFS")
        self.instrument_dbu = QDoubleSpinBox()
        self.instrument_dbu.setRange(-200, 200)
        self.instrument_dbu.setDecimals(3)
        self.instrument_dbu.setSuffix(" dBu")
        top_left, top_right = self._settings_form(), self._settings_form()
        self._calibration_top_left, self._calibration_top_right = top_left, top_right
        top_left.addRow("Output level", self.capture_level)
        top_right.addRow(self.instrument_calibration, self.instrument_dbu)
        calibration_grid = QGridLayout()
        calibration_grid.setColumnStretch(0, 1)
        calibration_grid.setColumnStretch(1, 1)
        calibration_grid.setHorizontalSpacing(24)
        calibration_grid.addLayout(top_left, 0, 0)
        calibration_grid.addLayout(top_right, 0, 1)
        calibration_grid.setRowMinimumHeight(1, 18)
        calibration_grid.addLayout(send_form, 2, 0, Qt.AlignmentFlag.AlignTop)
        calibration_grid.addLayout(return_form, 2, 1, Qt.AlignmentFlag.AlignTop)
        self._calibration_grid = calibration_grid
        box.addLayout(calibration_grid)
        self.instrument_calibration.toggled.connect(self.save_instrument_calibration)
        self.instrument_dbu.valueChanged.connect(self.save_instrument_calibration)
        self.capture_level.valueChanged.connect(self.save_capture_level)
        box.addWidget(button("Calibrate send and return…", self.calibrate_levels))
        box.addWidget(
            label(
                "These values are embedded in the exported model (.pnam parametric / .nam static) for plugin level calibration.",
                "muted",
            )
        )
        layout.addWidget(self.calibration_card)
        self.device.currentIndexChanged.connect(self._device_changed)
        self.output_device.currentIndexChanged.connect(lambda *_: self._device_changed())
        for spin in (
            self.input_channel,
            self.output_channel,
            self.loop_input,
            self.loop_output,
            self.instrument_input,
            self.monitor_left,
            self.monitor_right,
        ):
            spin.currentIndexChanged.connect(self.save_audio)
        self.loop_enabled.toggled.connect(self.save_audio)
        self.buffer.currentIndexChanged.connect(self.save_audio)
        self._install_settings_alignment()
        optimization, panel = card("Hardware optimization")
        self.hardware_optimization_status = label("Hardware defaults", "muted")
        panel.addWidget(self.hardware_optimization_status)
        panel.addWidget(label(
            "Run tuning to select local optimizations, or Run benchmark to measure training speed "
            "without changing them. Stop training first. Kaggle and Colab use hardware defaults.", "muted"))
        row = QHBoxLayout()
        self.hardware_benchmark_buttons = [
            button("Run tuning", self.run_hardware_benchmark),
            button("Run benchmark", self.run_performance_benchmark),
            button("View results", self.show_hardware_benchmark_results),
            button("Edit configuration…", self.edit_hardware_optimization),
            button("Reset optimization", self.reset_hardware_optimization),
            button("Export profile…", self.export_hardware_profile),
            button("Import profile…", self.import_hardware_profile),
        ]
        for item in self.hardware_benchmark_buttons[:3]:
            row.addWidget(item)
        panel.addLayout(row)
        transfer = QHBoxLayout()
        for item in self.hardware_benchmark_buttons[3:]:
            transfer.addWidget(item)
        transfer.addStretch()
        panel.addLayout(transfer)
        self.hardware_cancel_button = button("Cancel benchmark", self.cancel_hardware_benchmark)
        self.hardware_cancel_button.hide()
        panel.addWidget(self.hardware_cancel_button)
        layout.addWidget(optimization)
        QTimer.singleShot(0, self.refresh_hardware_optimization)

    def refresh_hardware_optimization(self):
        from .hardware_optimization import status
        if not getattr(self, "_hardware_benchmark", None):
            self.hardware_optimization_status.setText(status())

    def run_hardware_benchmark(self):
        self._start_hardware_measurement(False)

    def run_performance_benchmark(self):
        self._start_hardware_measurement(True)

    def _start_hardware_measurement(self, performance):
        queue = self.queue_controller
        if (getattr(self, "_hardware_benchmark", None) or self.busy()
                or queue.preparing or any(queue.local_ids.values()) or any(queue.remote_ids.values())
                or getattr(self, "export_worker", None)):
            self.notify_error("Stop or pause training and other active work before running the benchmark.")
            return
        queue.hardware_benchmark_active = True
        process = QProcess(self)
        self._hardware_benchmark = process
        self._hardware_benchmark_output = ""
        self._hardware_benchmark_cancelled = False
        self._hardware_benchmark_performance = performance
        for item in self.hardware_benchmark_buttons:
            item.setEnabled(False)
        self.hardware_cancel_button.setText("Cancel benchmark" if performance else "Cancel tuning")
        self.hardware_cancel_button.show()
        self.hardware_optimization_status.setText("Running performance benchmark…" if performance else "Running hardware tuning…")
        process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        process.readyReadStandardOutput.connect(self._hardware_benchmark_read)
        process.finished.connect(self._hardware_benchmark_finished)
        process.errorOccurred.connect(self._hardware_benchmark_error)
        args = (["--performance-benchmark"] if performance else
                ["--hardware-benchmark", "all", str(self.advanced_fields["ny"].value()),
                 str(self.batch_size.value()), str(self.advanced_fields["trainable_ir_taps"].currentData() or 32)])
        if not getattr(sys, "frozen", False):
            args = ["-m", "paranam", *args]
        process.start(sys.executable, args)

    def _hardware_benchmark_read(self):
        process = getattr(self, "_hardware_benchmark", None)
        if process is not None:
            data = bytes(process.readAllStandardOutput()).decode(errors="replace")
            self._hardware_benchmark_output = (self._hardware_benchmark_output + data)[-24000:]
            if lines := data.strip().splitlines():
                self.hardware_optimization_status.setText(lines[-1][:350])

    def _hardware_benchmark_error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self._hardware_benchmark_finished(1, QProcess.ExitStatus.CrashExit)

    def _hardware_benchmark_finished(self, code, exit_status):
        process = getattr(self, "_hardware_benchmark", None)
        if process is None:
            return
        self._hardware_benchmark_read()
        self._hardware_benchmark = None
        self.queue_controller.hardware_benchmark_active = False
        self.hardware_cancel_button.hide()
        for item in self.hardware_benchmark_buttons:
            item.setEnabled(True)
        self.refresh_hardware_optimization()
        if not self._hardware_benchmark_cancelled:
            if code or exit_status != QProcess.ExitStatus.NormalExit:
                self.notify_error(("Performance benchmark" if self._hardware_benchmark_performance else "Hardware tuning") +
                                  " failed. Previous results and optimization retained.\n" +
                                  self._hardware_benchmark_output[-1600:])
            elif self._hardware_benchmark_performance:
                self.show_hardware_benchmark_results()
        process.deleteLater()
        self.queue_controller.tick()

    def cancel_hardware_benchmark(self):
        if process := getattr(self, "_hardware_benchmark", None):
            self._hardware_benchmark_cancelled = True
            process.kill()

    def show_hardware_benchmark_results(self):
        from .hardware_optimization import load, benchmark_gains, CPUGRAD_WORKLOAD_LABELS
        result = {key: (profile or {}).get("benchmark_results", (profile or {}).get("results", [])) for key in ("cpu", "vulkan")
                  if (profile := load(key))}
        dialog = QMessageBox(self)
        dialog.setWindowTitle("Hardware optimization results")
        lines = []
        for backend, rows in result.items():
            for row in rows:
                gains = benchmark_gains(backend, row)
                row["gain_percent"] = gains
                parts = ", ".join(f"{key}: {value:+.1f}%" if value is not None else f"{key}: N/A"
                                  for key, value in gains.items())
                workload = CPUGRAD_WORKLOAD_LABELS.get(row.get("workload", "static"), "Static")
                kind = f"{workload} " if "cpu_step_ms" in row else ""
                if row.get("packed"):
                    precision = f" {16 if row.get('half') else 32}-bit" if backend == "vulkan" else ""
                    lines.append(f"{'GPU' if backend == 'vulkan' else 'CPU'} {workload}{precision} (packed Full+Lite): {parts}")
                else:
                    lines.append(f"{kind}{'GPU' if backend == 'vulkan' else 'CPU'} {row['channels']}ch, "
                                 f"NY {row['frames']}, batch {row['batch']}: {parts}")
        from .performance_benchmark import load_results, format_results
        performance = load_results()
        dialog.setText(self.hardware_optimization_status.text() + "\n\nMeasured tuning gain vs default (source hardware, before manual edits):\n"
                       + ("\n".join(lines) or "No tuning results") +
                       "\n\nPerformance benchmark (current choices at time of measurement):\n" +
                       (format_results(performance, phases=False) if performance else "Not run"))
        dialog.setDetailedText((format_results(performance) + "\n\n" if performance else "") +
                               json.dumps({"tuning": result, "performance": performance}, indent=2))
        dialog.exec()

    def edit_hardware_optimization(self):
        from .hardware_profile_editor import dialog
        if getattr(self,"_hardware_benchmark",None):
            return
        if dialog(self):
            self.refresh_hardware_optimization()

    def export_hardware_profile(self):
        from PySide6.QtWidgets import QInputDialog
        from .hardware_optimization import load
        from .hardware_profile_io import export_profile
        if getattr(self, "_hardware_benchmark", None):
            return
        names = {"GPU": "vulkan", "CPU": "cpu"}
        available = [name for name, backend in names.items() if load(backend)]
        if not available:
            self.notify_error("Run tuning or edit the hardware configuration before exporting a profile.")
            return
        name, ok = QInputDialog.getItem(self, "Export hardware profile", "Backend:", available, 0, False)
        if not ok:
            return
        path, _ = self.choose_save_file("Export hardware profile", names[name] + "-profile.json", "JSON (*.json)")
        if path:
            try:
                export_profile(names[name], path)
            except (OSError, ValueError) as error:
                self.notify_error(error)

    def import_hardware_profile(self):
        from .hardware_profile_io import import_profile
        if getattr(self, "_hardware_benchmark", None):
            return
        path, _ = self.choose_open_file("Import hardware profile", "JSON (*.json)")
        if not path:
            return
        if QMessageBox.question(self, "Import hardware profile?",
            "Replace the saved profile for the imported backend? Running jobs retain their existing settings. "
            "Imported benchmark times were measured on the source hardware. Vulkan choices only apply to exact "
            "GPU, driver and geometry matches; other cases use defaults.") != QMessageBox.StandardButton.Yes:
            return
        try:
            import_profile(path)
            self.refresh_hardware_optimization()
        except (OSError, ValueError, RecursionError) as error:
            self.notify_error(error)

    def reset_hardware_optimization(self):
        from .hardware_optimization import reset
        try:
            reset()
            self.refresh_hardware_optimization()
        except OSError as error:
            self.notify_error(error)

    def _controls(self, layout):
        layout.addWidget(label("DEFINE THE RANGE", "eyebrow"))
        layout.addWidget(label("Which controls shape your tone?", "title"))
        layout.addWidget(
            label(
                "Add every knob and switch you want to learn. The capture plan covers each switch combination.",
                "muted",
            )
        )
        kind_card, kind_box = card("Model type")
        self.capture_kind = QComboBox()
        self.capture_kind.addItem("Parametric", "parametric")
        self.capture_kind.addItem("Static", "static")
        kind_box.addWidget(self.capture_kind)
        layout.addWidget(kind_card)
        self.capture_kind.currentIndexChanged.connect(self.save_preferences)
        self.control_card, box = card("Rig controls")
        self.control_strip = PlanControlScene()
        self.control_strip.selected.connect(self.select_control)
        self.control_strip.reordered.connect(self.reorder_controls)
        self.control_strip.add_requested.connect(self.add_control)
        self.control_strip.remove_requested.connect(self.remove_control)
        box.addWidget(self.control_strip)
        self.control_editor = QFrame()
        self.control_editor.setObjectName("card")
        editor = QVBoxLayout(self.control_editor)
        editor.setContentsMargins(14, 12, 14, 12)
        editor.addWidget(label("CONTROL SETTINGS", "eyebrow"))
        editor_form = QFormLayout()
        self.control_name = QLineEdit()
        self.control_name.setPlaceholderText("Control name")
        self.control_kind = QComboBox()
        self.control_kind.addItem("Knob", "knob")
        self.control_kind.addItem("Switch", "switch")
        editor_form.addRow("Name", self.control_name)
        editor_form.addRow("Type", self.control_kind)
        editor.addLayout(editor_form)
        self.control_pages = QStackedWidget()
        knob_page = QWidget()
        knob_form = QFormLayout(knob_page)
        self.control_min, self.control_max, self.control_step, self.control_default = [QDoubleSpinBox() for _ in range(4)]
        for field in (self.control_min, self.control_max, self.control_default):
            field.setRange(-10000, 10000)
            field.setDecimals(3)
        self.control_step.setRange(0.001, 10000)
        self.control_step.setDecimals(3)
        self.control_bias = QComboBox()
        self.control_bias.addItem("Uniform range", "linear")
        self.control_bias.addItem("Lower-half density", "lower")
        self.control_bias.addItem("Upper-half density", "upper")
        self.control_gain = QCheckBox("Gain / Drive")
        self.control_clean_volume = QCheckBox("Linear volume")
        self.control_mute_min = QCheckBox("Mute at minimum")
        self.control_mute_max = QCheckBox("Mute at maximum")
        for mute in (self.control_mute_min, self.control_mute_max):
            mute.setToolTip("Teach the neural model to output silence at this endpoint without recording the muted position or changing the exported model format.")
        for caption, field in (("Minimum", self.control_min), ("Maximum", self.control_max), ("Step", self.control_step), ("Default", self.control_default), ("Capture density", self.control_bias), ("", self.control_gain), ("", self.control_clean_volume), ("", self.control_mute_min), ("", self.control_mute_max)):
            knob_form.addRow(caption, field)
        switch_page = QWidget()
        switch_layout = QVBoxLayout(switch_page)
        switch_layout.setContentsMargins(0, 0, 0, 0)
        switch_form = QFormLayout()
        self.switch_mode = QComboBox()
        self.switch_mode.addItem("Simple Switch", "simple")
        self.switch_mode.addItem("Complex Switch", "complex")
        self.switch_default = QComboBox()
        self.switch_mode.addItem("Complex switch from different audio inputs", "inputs")
        switch_form.addRow("Planning", self.switch_mode)
        switch_form.addRow("Default", self.switch_default)
        switch_layout.addLayout(switch_form)
        switch_layout.addWidget(label("Positions (physical order)", "muted"))
        self.switch_positions = SwitchPositionsList()
        self._switch_edit_timer = QTimer(self, singleShot=True, interval=0)
        self._switch_edit_timer.timeout.connect(self._finish_switch_positions_changed)
        self.switch_positions.setItemDelegate(SwitchPositionDelegate(self.switch_positions))
        self.switch_positions.setEditTriggers(QAbstractItemView.EditTrigger.DoubleClicked | QAbstractItemView.EditTrigger.EditKeyPressed)
        self.switch_positions.setAccessibleName("Switch positions in physical order")
        self.switch_positions.setMinimumHeight(150)
        switch_layout.addWidget(self.switch_positions)
        position_buttons = QHBoxLayout()
        self.switch_add_button = button("Add position", self.add_switch_position)
        self.switch_delete_button = button(
            "Delete", lambda: self.remove_switch_position(self.switch_positions.currentRow())
        )
        self.switch_up_button = button("Move up", lambda: self.move_switch_position(-1))
        self.switch_down_button = button("Move down", lambda: self.move_switch_position(1))
        for control_button in (
            self.switch_add_button, self.switch_delete_button,
            self.switch_up_button, self.switch_down_button,
        ):
            position_buttons.addWidget(control_button)
        position_buttons.addStretch()
        switch_layout.addLayout(position_buttons)
        self.control_pages.addWidget(knob_page)
        self.control_pages.addWidget(switch_page)
        editor.addWidget(self.control_pages)
        self.control_kind.currentIndexChanged.connect(self.control_pages.setCurrentIndex)
        self.switch_positions.itemChanged.connect(self._switch_positions_changed)
        self.switch_positions.currentRowChanged.connect(self._update_switch_position_buttons)
        self._update_switch_position_buttons()
        self.control_clean_volume.toggled.connect(self._control_volume_changed)
        self.control_gain.toggled.connect(
            lambda checked: self.control_clean_volume.setEnabled(not checked)
        )
        for field in (self.control_name, self.control_min, self.control_max, self.control_step, self.control_default):
            field.editingFinished.connect(self.save_control)
        for field in (self.control_kind, self.control_bias, self.switch_default):
            field.currentIndexChanged.connect(self.save_control)
        for field in (self.control_gain, self.control_clean_volume, self.control_mute_min, self.control_mute_max):
            field.clicked.connect(self.save_control)
        self.switch_mode.currentIndexChanged.connect(self._switch_planning_changed)
        self.control_error = label("", "muted")
        editor.addWidget(self.control_error)
        self.control_error.hide()
        box.addWidget(self.control_editor)
        self.rules_card, rules_box = card("Rules")
        rules_box.addWidget(label(
            "Avoid excludes unstable settings; Mute excludes silent combinations "
            "and teaches the network silence with virtual anchors. "
            "Conditions combine with AND, e.g. Gain I = 0 AND Gain II = 0.",
            "muted",
        ))
        self.plan_rule_list = QListWidget()
        self.plan_rule_list.setAccessibleName("Plan rules")
        self.plan_rule_list.setMaximumHeight(120)
        self.plan_rule_list.itemDoubleClicked.connect(lambda _: self.edit_plan_rule())
        rules_box.addWidget(self.plan_rule_list)
        rule_buttons = QHBoxLayout()
        self.add_rule_button = button("Add rule", lambda: self.edit_plan_rule(add=True))
        self.edit_rule_button = button("Edit", lambda: self.edit_plan_rule())
        self.delete_rule_button = button("Delete", self.delete_plan_rule)
        for item in (self.add_rule_button, self.edit_rule_button, self.delete_rule_button):
            rule_buttons.addWidget(item)
        rule_buttons.addStretch()
        rules_box.addLayout(rule_buttons)
        self.plan_rule_list.currentRowChanged.connect(self._update_plan_rule_buttons)
        layout.addWidget(self.control_card)
        layout.addWidget(self.rules_card)
        self.signal_card, box = card("Input signal")
        signal_form = QFormLayout()
        signal_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.signal_mode = QComboBox()
        self.signal_mode.addItem("Standard — bundled TONE3000 sweep", "standard")
        self.signal_mode.addItem("TTS input v11 — bundled", "tts")
        self.signal_mode.addItem("Truncated (Phillip Self)", "trunc")
        self.signal_mode.addItem("Faverooo CaptureStimulus (bundled)", "faverooo")
        self.signal_mode.addItem(
            "Custom — choose a training WAV from this computer", "custom"
        )
        signal_form.addRow("Training input", self.signal_mode)
        self.signal_strategy = QComboBox()
        self.signal_strategy.addItem("Full length", "full")
        self.signal_strategy.addItem("Fixed anchor + rotating chunks", "chunks")
        signal_form.addRow("Capture signal strategy", self.signal_strategy)
        # A selectable single-line path avoids clipped word-wrapped labels
        # in macOS QFormLayout rows.
        self.custom_label = QLineEdit("No custom file selected")
        self.custom_label.setReadOnly(True)
        self.custom_label.setStyleSheet(
            "QLineEdit { background: transparent; border: none; "
            "color: #969696; padding: 0; }"
        )
        signal_form.addRow("Custom file", self.custom_label)
        self.custom_button = button("Choose custom training WAV…", self.import_inputs)
        signal_form.addRow(self.custom_button)
        self.chunk_seconds = QDoubleSpinBox()
        self.chunk_seconds.setDecimals(6)
        self.chunk_seconds.setRange(1, 1e9)
        self.chunk_seconds.setValue(10)
        self.chunk_seconds.setSuffix(" s")
        self.chunk_seconds.valueChanged.connect(self.save_preferences)
        self.anchor_seconds = QDoubleSpinBox()
        self.anchor_seconds.setDecimals(6)
        self.anchor_seconds.setRange(1, 1e9)
        self.anchor_seconds.setValue(10)
        self.anchor_seconds.setSuffix(" s")
        self.anchor_seconds.valueChanged.connect(self.save_preferences)
        signal_form.addRow("Fixed anchor duration", self.anchor_seconds)
        signal_form.addRow("Chunk duration", self.chunk_seconds)
        self.signal_form = signal_form
        validation_label = label("validation.wav · bundled fixed reference", "muted")
        validation_label.setWordWrap(False)
        validation_label.setToolTip(
            "validation.wav · fixed original from the trainer repository · bundled in the installer"
        )
        signal_form.addRow("Validation input", validation_label)
        box.addLayout(signal_form)
        box.addWidget(
            label(
                "Custom WAVs must be mono at 48 kHz. Anchor + chunks trains on an adjustable fixed anchor and a rotating chunk after it. Bundled inputs keep their original timing lead and Train ESR reference. Custom inputs start the anchor at the beginning of the file and receive separate timing and ESR references. Newly generated WAVs leave 0.4 seconds of silence between the chunk and the 9-second Train ESR reference.",
                "muted",
            )
        )
        self.signal_mode.currentIndexChanged.connect(self.save_preferences)
        self.signal_strategy.currentIndexChanged.connect(self.save_preferences)
        layout.addWidget(self.signal_card)
        self.metadata_card, metadata_box = card(
            "Model metadata / defaults for static captures"
        )
        self.metadata_editor = MetadataEditor()
        self.metadata_editor.changed.connect(self.save_metadata)
        metadata_box.addWidget(self.metadata_editor)
        layout.addWidget(self.metadata_card)
        self.plan_card, box = card("Capture plan")
        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.mode = QComboBox()
        self.mode.addItem("Normal — capture the plan, then train", "normal")
        self.mode.addItem(
            "Active learning — suggest informative captures in rounds",
            "active_learning",
        )
        self.plan_form = form
        # The selector and active-learning implementation are retained for later.
        form.addRow("Training method", self.mode)
        form.setRowVisible(self.mode, False)
        # Give the model format the whole row, rather than squeezing its
        # text into a narrow field column on macOS.
        form.addRow(self._model_format_label())
        self.n_train, self.n_validation = QSpinBox(), QSpinBox()
        for count_field in (self.n_train, self.n_validation):
            count_field.setMinimumWidth(132)
            count_field.setMinimumHeight(40)
        self.n_train.setRange(1, 1000000)
        self.n_validation.setRange(0, 1000000)
        self.seed = QSpinBox()
        self.seed.setRange(0, 2**31 - 1)
        self.lhs_method = QComboBox()
        self.lhs_method.addItem("Standard LHS", "standard")
        self.lhs_method.addItem("Maximin LHS", "maximin")
        self.lhs_method.addItem("Orthogonal LHS", "orthogonal")
        self.lhs_method.addItem("Near-orthogonal LHS", "near_orthogonal")
        self.lhs_method.addItem("Sobol", "sobol")
        self.lhs_method.addItem("Optimized LHS", "optimized")
        self.lhs_method.setToolTip(
            "Standard: random stratified Latin hypercube. Maximin: maximize the closest-pair "
            "distance over candidate designs. Orthogonal: strength-2 orthogonal-array LHS "
            "requiring p² samples per split and Complex Switch state, for prime p and "
            "at most p+1 dimensions (e.g. 9, 25, 49, 121). Near-orthogonal: minimize "
            "pairwise control correlations without those count restrictions. "
            "Sobol: scrambled low-discrepancy points (strongest with powers of two). "
            "Optimized LHS: improve low-dimensional coverage using centered discrepancy. "
            "Switch mapping and knob-grid rounding may reduce the ideal properties. "
            "The optional default capture is not part of the LHS/Sobol design."
        )
        self.corners = QCheckBox(
            "Include range-extreme captures for every knob/switch combination (corners)"
        )
        self.corners.setChecked(True)
        self.include_default_as_additional_capture = QCheckBox(
            "Include default as additional capture"
        )
        self.include_default_as_additional_capture.setChecked(True)
        self.include_default_as_additional_capture.setToolTip(
            "Enabled: add exactly one default-setting training capture in addition "
            "to the requested LHS/Sobol points. Disabled: do not include or reserve "
            "a default capture; sample only from the selected method, excluding "
            "the exact default combination. Existing plans are preserved until "
            "their Plan settings are edited and applied."
        )
        form.addRow("Training captures", self.n_train)
        form.addRow("Capture sampling method", self.lhs_method)
        form.addRow("Validation captures", self.n_validation)
        self.validation_method = QComboBox()
        self.validation_method.addItem("Independent sampling (current)", "independent")
        self.validation_method.addItem("Farthest from train (maximin)", "farthest")
        self.validation_method.setToolTip(
            "Independent sampling draws validation settings using the selected method. "
            "Farthest from train chooses on-grid validation points as far as possible "
            "from training LHS/default and corners, balancing Simple Switch states. "
            "Updating the plan keeps compatible recordings and skips unused takes."
        )
        form.addRow("Validation selection", self.validation_method)
        form.addRow("Reproducible plan seed", self.seed)
        form.addRow(self.include_default_as_additional_capture)
        form.addRow(self.corners)
        self.rounds, self.additions = QSpinBox(), QSpinBox()
        self.rounds.setRange(2, 10)
        self.additions.setRange(1, 100)
        form.addRow("Active-learning rounds", self.rounds)
        form.addRow("Additional captures per round", self.additions)
        box.addLayout(form)
        self.recommendation = label("", "muted")
        box.addWidget(self.recommendation)
        box.addWidget(
            button("Use recommended counts", lambda: self.refresh_recommendation(True))
        )
        box.addWidget(
            label(
                "Active learning trains independent parametric models and compares their Full/Lite predictions to suggest new settings.\n"
                "You return to the capture step for each new batch. Every new parametric export uses ParametricSlimmableContainer with Full + Lite.",
                "muted",
            )
        )
        # Keep the explanation for future restoration, but hide it for Normal-only training.
        self.active_learning_help = box.itemAt(box.count() - 1).widget()
        self.active_learning_help.hide()
        layout.addWidget(self.plan_card)
        self.n_train.valueChanged.connect(self._training_capture_count_changed)
        self.n_validation.valueChanged.connect(self._sync_capture_limits)
        for field in (
            self.n_train,
            self.n_validation,
            self.seed,
            self.rounds,
            self.additions,
        ):
            field.valueChanged.connect(self.save_preferences)
        self.corners.toggled.connect(self.save_preferences)
        self.include_default_as_additional_capture.toggled.connect(
            self._default_capture_toggled
        )
        self.lhs_method.currentIndexChanged.connect(self._sampling_method_changed)
        self.validation_method.currentIndexChanged.connect(self.save_preferences)
        self.mode.currentIndexChanged.connect(self.save_preferences)

    def _capture(self, layout):
        # Leave vertical room for the recordings table as the window grows.
        layout.setSpacing(16)
        options = QHBoxLayout()
        self.capture_order = QComboBox()
        self.capture_order.addItem("Fewer control changes", "controls")
        self.capture_order.addItem("Fewer knob moves (knobs ×10)", "knobs")
        self.capture_order.addItem("Knobs low → high (reset from below)", "monotonic")
        self.capture_order.addItem("Alternate high / low gain and volume", "alternate")
        self.capture_order.setToolTip("Knob moves cost 10 switch flips. Low → high sweeps require resetting inner knobs from below. Alternate estimates gain / volume levels.")
        self.capture_order.currentIndexChanged.connect(self._capture_order_changed)
        self.capture_order.setAccessibleName("Capture order")
        options.addStretch(1)
        self.monitor_return = QCheckBox("Monitor Return")
        self.monitor_return.setToolTip("Send the live Return input to the selected Monitor outputs during capture.")
        self.verify_asio_timing = QCheckBox(
            "Check timing stability before each capture"
        )
        defaults = AudioSettingsModel()
        self.monitor_return.setChecked(defaults.monitor_return_enabled)
        self.verify_asio_timing.setChecked(defaults.verify_asio_timing)
        self.verify_asio_timing.setToolTip(
            "With a clean loopback, wait for stable timing and check for changes during "
            "each take on any audio backend. The first check can take a few minutes. "
            "Turning this off skips the extra probes."
        )
        self.monitor_return.toggled.connect(
            lambda checked: self._save_capture_audio_option("monitor_return_enabled", checked)
        )
        self.verify_asio_timing.toggled.connect(
            lambda checked: self._save_capture_audio_option("verify_asio_timing", checked)
        )
        options.addWidget(self.monitor_return)
        options.addWidget(self.verify_asio_timing)
        layout.addLayout(options)
        layout.addWidget(label("BRING YOUR RIG INTO THE MODEL", "eyebrow"))
        layout.addWidget(label("Set. Record. Repeat.", "title"))
        self.capture_summary = label("Generate a capture plan to begin.", "muted")
        layout.addWidget(self.capture_summary)
        self.static_card, static_box = card("Static capture")
        self.static_name = QLineEdit()
        self.static_name.setPlaceholderText("Name for this A2 model")
        self.static_name.editingFinished.connect(self.rename_static)
        static_box.addWidget(self.static_name)
        static_actions = QHBoxLayout()
        static_actions.addWidget(button("Add static capture…", self.add_static))
        static_actions.addWidget(button("Inputs…", self.edit_static_inputs))
        self.delete_static_button = button("Delete selected capture…", self.delete_static)
        self.delete_static_button.setEnabled(False)
        static_actions.addWidget(self.delete_static_button)
        static_box.addLayout(static_actions)
        layout.addWidget(self.static_card)
        self.scene = ControlScene()
        layout.addWidget(self.scene)
        row = QHBoxLayout()
        self.rig_ready = QCheckBox("My rig matches the control positions shown above")
        self.record_button = button("Record this setting", self.record, True)
        self.cancel_button = button("Cancel capture", self.cancel_capture)
        row.addWidget(self.rig_ready, 1)
        row.addWidget(self.record_button)
        self.load_capture_button = button("Load WAV", self.load_static_wav)
        self.load_capture_button.setToolTip(
            "Import one or more mono returns for the input selected in Plan. Timing is detected automatically when reliable. "
            "Each file becomes a named static capture."
        )
        self.load_capture_button.hide()
        row.addWidget(self.load_capture_button)
        row.addWidget(self.cancel_button)
        self.recheck_captures_button = button("Re-check all captures", self.recheck_captures)
        self.recheck_captures_button.setEnabled(False)
        self.recheck_captures_button.setToolTip(
            "Re-run offline quality checks on saved captures and raw passes; "
            "no audio interface required. Audio and delay labels are unchanged."
        )
        row.addWidget(self.recheck_captures_button)
        self.volume_check_button = button(
            "Review volume check", self.review_volume_check
        )
        self.volume_check_button.hide()
        row.addWidget(self.volume_check_button)
        layout.addLayout(row)
        self.capture_progress = QProgressBar()
        self.capture_progress.setRange(0, 100)
        # Keep operation feedback, but don't dedicate a row to idle instructions.
        progress_row = QHBoxLayout()
        progress_row.setSpacing(8)
        self.capture_status = label("", "muted")
        self.capture_status.setMaximumWidth(360)
        progress_row.addWidget(self.capture_progress, 1)
        progress_row.addWidget(self.capture_status)
        layout.addLayout(progress_row)
        self.capture_passes = QComboBox()
        for title, count in (("Single pass", 1), ("2 passes", 2), ("4 passes", 4)):
            self.capture_passes.addItem(title, count)
        self.capture_passes.setAccessibleName("Capture passes")
        self.capture_passes.setToolTip("Record the same setting repeatedly, check and align each recording, then average the samples. Volume calibration keeps its dedicated procedure.")
        self.capture_passes.currentIndexChanged.connect(self._capture_passes_changed)
        self.capture_repeat = QCheckBox("Tube drift/wear check")
        self.capture_repeat.setFixedHeight(26)
        self.capture_repeat.setToolTip("Drift check: repeat the first training setting at the end with exactly the same input. Kept for comparison and excluded from training.")
        self.capture_repeat.toggled.connect(self._capture_repeat_changed)
        options.insertWidget(0, self.capture_repeat)
        self.mark_mute_button = button(
            "Mark as mute", lambda: self.classify_selected_capture("mute")
        )
        self.mark_mute_button.setToolTip(
            "No WAV required. Add an exact virtual silence target and adapt the remaining "
            "training plan. Does not assume any other setting is muted."
        )
        self.mark_avoid_button = button(
            "Mark as unstable", lambda: self.classify_selected_capture("avoid")
        )
        self.mark_avoid_button.setToolTip(
            "Exclude this unstable or unwanted combination from training and validation "
            "without changing captures already recorded."
        )
        row.addWidget(self.mark_mute_button)
        row.addWidget(self.mark_avoid_button)
        self.mark_capture_actions = (
            self.mark_mute_button, self.mark_avoid_button,
        )
        filters = QHBoxLayout()
        filters.setSpacing(4)
        self.capture_filter_label = QLabel("Filter:")
        self.capture_filter_label.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
        filters.addWidget(self.capture_filter_label)
        self.capture_filter_control = QComboBox()
        self.capture_filter_control.addItem("All controls", None)
        self.capture_filter_operator = QComboBox()
        self.capture_filter_operator.addItems(["=", "<", ">"])
        self.capture_filter_value = QLineEdit()
        self.capture_filter_value.setPlaceholderText("Value")
        self.capture_filter_status = QComboBox()
        self.capture_filter_status.addItem("All statuses", None)
        self.capture_filter_warning = QComboBox()
        for title, value in (("All warnings", None), ("With warnings", True), ("Without warnings", False)):
            self.capture_filter_warning.addItem(title, value)
        self._capture_filters = (self.capture_filter_control, self.capture_filter_operator,
                                 self.capture_filter_value, self.capture_filter_status,
                                 self.capture_filter_warning)
        # The filters and capture options share a single, compact toolbar.
        # Let the fields shrink at smaller window sizes, while keeping the
        # complete options available in the drop-down lists.
        toolbar_fields = (*self._capture_filters, self.capture_passes, self.capture_order)
        layout.addLayout(filters)
        for widget in toolbar_fields:
            if widget is self.capture_passes:
                # Any surplus space separates the two groups, never the label
                # from its filters. Passes and order remain on the right.
                filters.addStretch(1)
            filters.addWidget(widget, 1)
            widget.ensurePolished()
        field_height = max(widget.sizeHint().height() for widget in self._capture_filters)
        widths = ((90, 160), (88, 110), (54, 100), (85, 145),
                  (100, 160), (150, 180), (140, 280))
        for widget, (minimum, maximum) in zip(toolbar_fields, widths):
            widget.setFixedHeight(field_height)
            widget.setMinimumWidth(minimum)
            widget.setMaximumWidth(maximum)
            widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            if isinstance(widget, QComboBox):
                # Preserve the complete selected text in the two short combos,
                # accounting for the final inherited style and font metrics.
                if widget in (self.capture_filter_operator, self.capture_passes):
                    widget.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
                else:
                    widget.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
                    widget.setMinimumContentsLength(1)
                # The native popup must remain readable even when its field is narrow.
                widget.view().setMinimumWidth(maximum)
        for widget in self._capture_filters:
            signal = widget.textChanged if isinstance(widget, QLineEdit) else widget.currentIndexChanged
            signal.connect(lambda *_: self._apply_capture_filters())
        self.capture_table = CaptureTable(0, 7)
        corner = self.capture_table.findChild(QAbstractButton)
        if corner:
            corner.setText("#")
        self.capture_table.setHorizontalHeaderLabels(
            [
                "Type",
                "Control settings",
                "Status",
                "Latency",
                "Peak (dBFS)",
                "Warnings",
                "Passes",
            ]
        )
        header = self.capture_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        header.setStretchLastSection(False)
        header.setMinimumSectionSize(55)
        for column, width in enumerate((70, 220, 85, 200, 110, 230, 70)):
            self.capture_table.setColumnWidth(column, width)
        saved = self.settings.value("capture_columns")
        if saved is not None:
            header.restoreState(saved)
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        header.sectionResized.connect(self.save_capture_columns)
        self.capture_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.capture_table.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )
        self.capture_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.capture_table.setItemDelegate(PreserveSelectionTextDelegate(self.capture_table))
        # Leave enough vertical slack for the table to grow smoothly when the
        # window is resized, even with the capture classification controls.
        self.capture_table.setMinimumHeight(260)
        self.capture_table.itemSelectionChanged.connect(self.select_capture)
        layout.addWidget(self.capture_table, 1)
        self.rig_ready.toggled.connect(self.update_enabled)
        self.rig_ready.toggled.connect(self._update_capture_blink)

    def _training(self, layout):
        layout.addWidget(label("TURN CAPTURES INTO AN INSTRUMENT", "eyebrow"))
        self.training_title = label("Train your ParametricSlimmableContainer.", "title")
        layout.addWidget(self.training_title)
        layout.addWidget(
            label(
                "Choose settings and metadata, then add a new independent training instance to the queue.",
                "muted",
            )
        )
        self.training_settings, box = card("Training settings")
        form = QFormLayout()
        self.epochs = QSpinBox()
        self.epochs.setRange(1, 100000)
        self.epochs.setValue(100)
        self.batch_size = QSpinBox()
        self.batch_size.setRange(1, 128)
        self.batch_size.setValue(16)
        self.batch_size.setToolTip(
            "16 matches the official A2 recipe. Reduce it if GPU memory is insufficient; it can also be changed before resuming."
        )
        self.accelerator = QComboBox()
        self.accelerator.addItem("Auto", "auto")
        self.accelerator.setItemData(0, "Use the local benchmark, or prefer GPU when no result is available.",
                                     Qt.ItemDataRole.ToolTipRole)
        self.accelerator.addItem("GPU", "gpu")
        self.accelerator.addItem("CPU", "cpu")
        self._refresh_local_training_devices()
        self.accelerator.addItem("Kaggle", "kaggle")
        self.accelerator.setItemData(
            self.accelerator.count() - 1, "Uploads training captures to a private Kaggle dataset.",
            Qt.ItemDataRole.ToolTipRole,
        )
        self.accelerator.addItem("Colab", "colab_auto")
        form.addRow("Epochs per model / round", self.epochs)
        form.addRow("Training device", self.accelerator)
        # Cloud jobs always run the cpugrad GPU backend; the combo is kept
        # (hidden, single entry) only so saved preferences round-trip.
        self.cloud_training_engine = QComboBox()
        self.cloud_training_engine.addItem("GPU (cpugrad)", "vulkan")
        self.cloud_training_engine.setToolTip("Kaggle/Colab run the cpugrad GPU engine on the remote NVIDIA GPU.")
        self.cloud_engine_form = form
        form.addRow("Training engine", self.cloud_training_engine)
        form.setRowVisible(self.cloud_training_engine, False)
        self.cloud_training_engine.currentIndexChanged.connect(self.save_preferences)
        self.kaggle_account_button = button("Kaggle account…", self.configure_kaggle_account)
        form.addRow(self.kaggle_account_button)
        self.kaggle_account_button.hide()
        self.colab_account_button = button("Colab account and GPU…", self.configure_colab_account)
        form.addRow(self.colab_account_button)
        self.colab_account_button.hide()
        box.addLayout(form)
        self.advanced_toggle = QToolButton()
        self.advanced_toggle.setText("Advanced training settings")
        self.advanced_toggle.setCheckable(True)
        self.advanced_toggle.setArrowType(Qt.ArrowType.RightArrow)
        self.advanced_toggle.setToolButtonStyle(
            Qt.ToolButtonStyle.ToolButtonTextBesideIcon
        )
        box.addWidget(self.advanced_toggle)
        self.advanced_panel = QWidget()
        self.advanced_panel.setObjectName("advancedTraining")
        advanced_form = QFormLayout(self.advanced_panel)
        advanced_form.setContentsMargins(0, 0, 0, 0)
        advanced_form.addRow("Batch Size", self.batch_size)
        self.advanced_fields = {}
        for key, caption, initial, low, high, decimals in (
            ("learning_rate", "Learning Rate", 0.004, 1e-9, 10, 9),
            (
                "hypernetwork_learning_rate",
                "Hypernetwork Learning Rate",
                0.0004,
                1e-9,
                10,
                9,
            ),
            ("lr_decay", "LR Decay", 0.994, 0, 1, 9),
            ("hypernetwork_lr_decay", "Hypernetwork LR Decay", 0.994, 0, 1, 9),
            ("ny", "NY (samples)", 8192, 1, 1048576, 0),
            ("mrstft_weight", "MRSTFT Weight", 0.0005, 0, 10, 9),
            ("weight_decay", "Weight Decay", DEFAULT_WEIGHT_DECAY, 0, 10, 12),
        ):
            field = QSpinBox() if key == "ny" else QDoubleSpinBox()
            if decimals:
                field.setDecimals(decimals)
                field.setSingleStep(0.001 if key != "weight_decay" else 1e-7)
            field.setRange(low, high)
            field.setValue(initial)
            field.setFixedWidth(260)
            self.advanced_fields[key] = field
            advanced_form.addRow(caption, field)
        for key, caption, items, tooltip in (
            ("capture_combinations_per_batch", "Capture combinations per batch",
             [("1 (single capture)", 1), ("2", 2), ("4", 4), ("8", 8), ("Max", "max")],
             "Mix different knob settings in one optimizer update. Higher values may reduce GPU throughput."),
            ("learning_rate_scheduler", "Learning rate scheduler",
             [("Exponential decay", "exponential"), ("Adaptive exponential decay", "adaptive_exponential"),
              ("Cosine annealing", "cosine"), ("Constant", "constant")],
             "Duration-based schedules reach the final rate on the last planned update."),
            ("weight_averaging", "Weight averaging",
             [("Off", "off"), ("EMA", "ema"), ("SWA", "swa")],
             "EMA averages optimizer updates with an adaptive decay; SWA averages the second half of planned epochs. Validation/export use the average."),
        ):
            selector = QComboBox()
            for title, value in items:
                selector.addItem(title, value)
            selector.setToolTip(tooltip)
            self.advanced_fields[key] = selector
            advanced_form.addRow(caption, selector)
            selector.currentIndexChanged.connect(self.save_preferences)
        final_rate = QDoubleSpinBox()
        final_rate.setDecimals(3)
        final_rate.setRange(0.001, 100.)
        final_rate.setValue(2.)
        final_rate.setSuffix(" %")
        self.advanced_fields["final_learning_rate_percent"] = final_rate
        advanced_form.addRow("Final learning rate", final_rate)
        warmup = QDoubleSpinBox()
        warmup.setRange(0., 50.)
        warmup.setDecimals(2)
        warmup.setValue(3.)
        warmup.setSuffix(" %")
        warmup.setToolTip("Warm-up fraction for duration-based schedules (20–2000 steps, at most half the run). Zero disables warm-up.")
        self.advanced_fields["learning_rate_warmup_percent"] = warmup
        advanced_form.addRow("LR warm-up", warmup)
        guard = QCheckBox("Adaptive gradient clipping")
        guard.setToolTip("Clip each independent model group relative to its running gradient norm; fixed clipping remains an upper limit.")
        self.advanced_fields["adaptive_gradient_clipping"] = guard
        advanced_form.addRow(guard)
        from nam.models.losses import (
            DEFAULT_RMS_LEVEL_WEIGHT,
            DEFAULT_SEGMENT_ESR_MIN_RMS_DBFS,
            RMS_LEVEL_LOSS_MODE,
            RMS_LEVEL_WEIGHT_RANGE,
            SEGMENT_ESR_RMS_RANGE_DBFS,
        )

        waveform_loss = QComboBox()
        waveform_loss.addItem("MSE", "mse")
        waveform_loss.addItem("ESR per segment", "segment_esr")
        waveform_loss.addItem("Dual File-normalized ESR (Faverooo)", "dual_file_esr")
        waveform_loss.addItem("Dual File-normalized ESR + RMS level (dB)", RMS_LEVEL_LOSS_MODE)
        waveform_loss.setToolTip(
            "Choose the waveform objective for parametric training. The RMS level "
            "option also matches raw RMS in dB on active windows. Synthetic Mute "
            "targets keep their separate loss. Reported ESR stays the same."
        )
        self.advanced_fields["waveform_loss"] = waveform_loss
        advanced_form.addRow("Waveform loss", waveform_loss)
        waveform_loss.currentIndexChanged.connect(self._waveform_loss_changed)
        threshold = QDoubleSpinBox()
        threshold.setRange(*SEGMENT_ESR_RMS_RANGE_DBFS)
        threshold.setDecimals(1)
        threshold.setValue(DEFAULT_SEGMENT_ESR_MIN_RMS_DBFS)
        threshold.setSuffix(" dBFS")
        threshold.setFixedWidth(260)
        threshold.setToolTip("Skip real windows below this target RMS in the segment ESR term.")
        self.advanced_fields["segment_esr_min_rms_dbfs"] = threshold
        advanced_form.addRow("Minimum target RMS for ESR", threshold)
        for key, caption, initial, low, high in (
            ("dual_pre_emphasis", "Pre-emphasis coefficient", 0.85, 0.0, 1.0),
            ("dual_raw_weight", "Raw MSE weight", 1.0, 0.0, 100.0),
            ("dual_floor_db", "Relative energy floor (dB)", 30.0, 0.1, 199.9),
        ):
            field = QDoubleSpinBox()
            field.setDecimals(4)
            field.setRange(low, high)
            field.setValue(initial)
            field.setFixedWidth(260)
            self.advanced_fields[key] = field
            advanced_form.addRow(caption, field)
            if key == "dual_floor_db":
                field.setToolTip(
                    "Minimum normalization energy for Dual File ESR, in dB below "
                    "the median energy of real training captures. Lower values "
                    "apply a stronger floor, preventing very quiet captures from "
                    "dominating the loss. Synthetic mutes are excluded."
                )
                advanced_form.labelForField(field).setToolTip(field.toolTip())
        waveform_scale = QDoubleSpinBox()
        waveform_scale.setDecimals(9)
        waveform_scale.setRange(*WAVEFORM_LOSS_SCALE_RANGE)
        waveform_scale.setSingleStep(0.001)
        waveform_scale.setValue(DEFAULT_WAVEFORM_LOSS_SCALE)
        waveform_scale.setFixedWidth(260)
        waveform_scale.setToolTip(
            "Multiply the Dual File ESR waveform term, including synthetic mutes only when reference normalization is enabled. 1 = default. "
            "0.007924466 approximately matches the old -18 dBFS RMS-normalized MSE "
            "when pre-emphasis is 0, raw weight is 1 and neither energy floor is active. "
            "Does not scale MRSTFT, RMS level loss or reported ESR."
        )
        self.advanced_fields["waveform_loss_scale"] = waveform_scale
        advanced_form.addRow("Waveform Loss Scale", waveform_scale)
        mute_weight = QDoubleSpinBox()
        mute_weight.setDecimals(4)
        mute_weight.setRange(0., 100.)
        mute_weight.setSingleStep(.1)
        mute_weight.setValue(1.)
        mute_weight.setFixedWidth(260)
        mute_weight.setToolTip("Relative weight of synthetic Mute captures only. By default weight 1 reproduces the 0.10.2 MSE objective. Enable reference normalization to use the alternate ESR-based penalty. 0 disables their waveform penalty.")
        self.advanced_fields["synthetic_mute_loss_weight"] = mute_weight
        advanced_form.addRow("Synthetic Mute Loss Weight", mute_weight)
        mute_normalized = QComboBox()
        mute_normalized.addItem("MSE (0.10.2 compatible)", False)
        mute_normalized.addItem("Reference-normalized ESR", True)
        mute_normalized.setToolTip(
            "Off (default): ESR objectives use ordinary weighted MSE for mute captures, as in 0.10.2. "
            "On: use the median real capture energy and, for Dual File ESR, the pre-emphasis term.")
        self.advanced_fields["synthetic_mute_loss_normalized"] = mute_normalized
        advanced_form.addRow("Synthetic Mute Loss", mute_normalized)
        mute_normalized.currentIndexChanged.connect(self.save_preferences)
        level_weight = QDoubleSpinBox()
        level_weight.setDecimals(4)
        level_weight.setRange(*RMS_LEVEL_WEIGHT_RANGE)
        level_weight.setSingleStep(0.01)
        level_weight.setValue(DEFAULT_RMS_LEVEL_WEIGHT)
        level_weight.setFixedWidth(260)
        level_weight.setToolTip("Weight of the RMS level penalty. Zero uses ordinary Dual File-normalized ESR.")
        self.advanced_fields["rms_level_weight"] = level_weight
        advanced_form.addRow("RMS level weight", level_weight)
        level_threshold = QDoubleSpinBox()
        level_threshold.setRange(*SEGMENT_ESR_RMS_RANGE_DBFS)
        level_threshold.setDecimals(1)
        level_threshold.setValue(DEFAULT_SEGMENT_ESR_MIN_RMS_DBFS)
        level_threshold.setSuffix(" dBFS")
        level_threshold.setFixedWidth(260)
        level_threshold.setToolTip("Skip windows below this target RMS in the level penalty.")
        self.advanced_fields["rms_level_min_rms_dbfs"] = level_threshold
        advanced_form.addRow("Minimum target RMS for level loss", level_threshold)
        rms = QCheckBox("RMS loss normalization")
        rms.setToolTip(
            "Weight each capture's training MSE relative to -18 dBFS RMS, "
            "with a -58 dBFS floor."
        )
        self.advanced_fields["rms_loss_normalization"] = rms
        advanced_form.addRow(rms)
        rms.toggled.connect(self.save_preferences)
        rms.toggled.connect(lambda _: self.refresh_loss_normalization_controls())
        exponent = QDoubleSpinBox()
        exponent.setRange(0.01, 2.0)
        exponent.setDecimals(2)
        exponent.setSingleStep(0.1)
        exponent.setValue(2.0)
        exponent.setFixedWidth(260)
        exponent.setToolTip(
            "Exponent applied to the per-capture RMS ratio in the MSE loss: "
            "0.01 = minimal RMS normalization, 1 = amplitude ratio, "
            "2 = squared ratio (original). Disable RMS to remove compensation."
        )
        self.advanced_fields["rms_loss_normalization_exponent"] = exponent
        advanced_form.addRow("RMS loss normalization exponent", exponent)
        snr_weighted = QCheckBox("SNR weighted loss normalization")
        snr_weighted.setChecked(False)
        snr_weighted.setToolTip(
            "Use measured pre-blip noise to scale training MSE by a capped linear "
            "reliability (minimum 10%) and MRSTFT by a gentler square-root "
            "reliability (minimum 20%). Segment ESR is unweighted. "
            "Legacy captures without raw recordings use unweighted SNR."
        )
        self.advanced_fields["snr_weighted_loss_normalization"] = snr_weighted
        advanced_form.addRow(snr_weighted)
        snr_weighted.toggled.connect(self.save_preferences)
        fit = QCheckBox("Fit MRSTFT")
        fit.setChecked(True)
        self.advanced_fields["fit_mrstft"] = fit
        advanced_form.insertRow(5, fit)
        fit.toggled.connect(self.advanced_fields["mrstft_weight"].setEnabled)
        floor = QDoubleSpinBox()
        floor.setRange(-300.0, 0.0)
        floor.setDecimals(1)
        floor.setValue(-300.0)
        floor.setSpecialValueText("Off")
        floor.setSuffix(" dBFS")
        floor.setFixedWidth(260)
        floor.setToolTip("Experimental: soften the MRSTFT log-magnitude penalty in quiet bins, relative to a full-scale sine. Spectral convergence is unchanged. Off preserves the current loss.")
        self.advanced_fields["mrstft_floor_dbfs"] = floor
        advanced_form.addRow("MRSTFT log-magnitude soft floor", floor)
        convergence = QCheckBox("MRSTFT spectral convergence")
        convergence.setChecked(True)
        convergence.setToolTip(
            "Include the spectral convergence term in the MRSTFT loss, as "
            "ParaNAM has always done. Uncheck to train with log-magnitude "
            "MRSTFT only. Independent of MRSTFT residual FFT; has no effect "
            "while Fit MRSTFT is off."
        )
        self.advanced_fields["mrstft_spectral_convergence"] = convergence
        advanced_form.addRow(convergence)
        convergence.toggled.connect(self.save_preferences)
        fit.toggled.connect(convergence.setEnabled)
        # Numeric advanced fields are connected once below, avoiding a capture-plan refresh.
        fit.toggled.connect(floor.setEnabled)
        fit.toggled.connect(self.save_preferences)
        optimizer = QComboBox()
        optimizer.addItem("Adam", "Adam")
        optimizer.addItem("AdamW", "AdamW")
        optimizer.setToolTip(
            "New training defaults to Adam. Resume requires the same optimizer as the saved checkpoint."
        )
        activation = QComboBox()
        activation.addItem("LeakyReLU (standard A2)", "LeakyReLU")
        activation.addItem("FastTanh (experimental)", "Fasttanh")
        activation.setToolTip("Smooth NAM Fasttanh acoustic activation; may reduce zippering on fading notes. Requires a compatible player and can be slower. Does not change the hypernetwork activation.")
        self.advanced_fields["a2_activation"] = activation
        advanced_form.addRow("A2 activation", activation)
        activation.currentIndexChanged.connect(self.save_preferences)
        ir = QComboBox()
        ir.addItem("Off", 0)
        for taps in (2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192):
            ir.addItem(f"{taps} taps", taps)
        ir.setToolTip("Experimental: jointly train a causal impulse response after each static A2 width. Exports a Sequential NAM containing WaveNet and Linear; requires a compatible player. The GPU benchmark can select a fused GPU FIR with a host fallback.")
        self.advanced_fields["trainable_ir_taps"] = ir
        advanced_form.addRow("Trainable impulse response", ir)
        ir.currentIndexChanged.connect(self.save_preferences)
        self.advanced_fields["optimizer"] = optimizer
        advanced_form.insertRow(0, "Optimizer", optimizer)
        optimizer.currentIndexChanged.connect(self.save_preferences)

        selection = QComboBox()
        selection.addItem("Lowest Validation ESR (current)", "validation")
        selection.addItem("Validation within 5%, then lowest Train ESR", "tolerance")
        selection.addItem("Combined ESR (alpha × Validation + (1-alpha) × Train)", "combined")
        selection.setToolTip(
            "Choose the Full and Lite checkpoints separately. Train ESR uses "
            "held-out audio at training knob settings. Tolerance chooses the "
            "lowest Train ESR among epochs within 5% of best Validation ESR."
        )
        self.advanced_fields["checkpoint_method"] = selection
        advanced_form.addRow("Checkpoint selection", selection)
        alpha = QDoubleSpinBox()
        alpha.setDecimals(3)
        alpha.setRange(0, 1)
        alpha.setSingleStep(0.05)
        alpha.setValue(0.75)
        alpha.setToolTip(
            "Combined ESR: alpha × Validation ESR + (1 - alpha) × Train ESR. "
            "Enabled only for Combined ESR checkpoint selection."
        )
        self.advanced_fields["checkpoint_alpha"] = alpha
        advanced_form.addRow("Checkpoint alpha", alpha)
        train_esr = QSpinBox()
        train_esr.setRange(1, 10)
        train_esr.setValue(1)
        train_esr.setToolTip(
            "Compute Train ESR at the first epoch, every N epochs and at the last epoch (1 = every epoch). The selected model's Train ESR is measured at export if needed. "
            "Validation ESR is always every epoch. Fast CPU and Vulkan only; ignored when checkpoint selection "
            "uses Train ESR."
        )
        self.advanced_fields["train_esr_every"] = train_esr
        advanced_form.addRow("Train ESR every N epochs", train_esr)
        train_esr.valueChanged.connect(self.save_preferences)
        selection.currentIndexChanged.connect(self.checkpoint_method_changed)
        preset = QComboBox()
        preset.addItem("HyperWavenet A2", "HyperA2")
        preset.addItem("FiLMA2 Neural (experimental)", "FiLMA2 Neural")
        preset.addItem("FiLMA2 Linear (experimental)", "FiLMA2 Linear")
        preset.setToolTip(
            "Selecting a submodel architecture resets its advanced values and batch size. You can customize them afterwards."
        )
        self.advanced_fields["hypernetwork_recipe"] = preset
        hyper_activation = QComboBox()
        from nam._hyper_activations import HIDDEN_ACTIVATIONS
        for name in HIDDEN_ACTIVATIONS:
            hyper_activation.addItem({"LearnablePReLU": "PReLU", "ParametricSwish": "Parametric Swish", "ParametricSoftplus": "Parametric Softplus", "AdaptiveTanh": "Adaptive Tanh", "Fasttanh": "FastTanh", "SiLU": "SiLU (Swish)", "GELU": "GELU (tanh approximation)"}.get(name, name), name)
        hyper_activation.setToolTip("Hidden conditioner activation only; the output stays linear. Changing submodel architecture selects its default activation automatically.")
        self.advanced_fields["hypernetwork_activation"] = hyper_activation
        advanced_form.addRow("HyperNetwork activations", hyper_activation)
        hyper_activation.currentIndexChanged.connect(self.save_preferences)
        flavor = QComboBox()
        flavor.addItem("Packed — Full + Lite", "packed")
        flavor.addItem("Only Full", "full")
        flavor.addItem("Only Lite", "lite")
        flavor.setToolTip("Train and export only the selected A2 width. Changing flavor starts an independent training job.")
        self.advanced_fields["a2_flavor"] = flavor
        advanced_form.insertRow(0, "Model size", flavor)
        flavor.currentIndexChanged.connect(self.save_preferences)
        advanced_form.insertRow(0, "Submodel architecture", preset)
        preset.activated.connect(self.apply_training_preset)
        rate_preset = QComboBox()
        hyper_rate_preset = QComboBox()
        for field in (rate_preset, hyper_rate_preset):
            field.addItem("Dataset-adaptive (√)", "a2_dataset_sqrt")
            field.addItem("per epoch", "manual")
            field.addItem("per 62 optimizer updates (A2 cadence)", "a2_updates")
            field.addItem("per 1,000 optimizer updates (Faverooo)", "fixed_1000")
            adaptive_tooltip = (
                "Decay every √(62 × optimizer updates per epoch) optimizer updates. "
                "The cadence is calculated from complete training batches and fixed for the job."
            )
            field.setItemData(field.findData("a2_dataset_sqrt"), adaptive_tooltip, Qt.ItemDataRole.ToolTipRole)
            field.setToolTip(
                "Cadence of this network's LR Decay. Legacy resumes retain the original checkpoint clock. "
                + adaptive_tooltip
            )
        self.advanced_fields["rate_preset"] = rate_preset
        self.advanced_fields["hypernetwork_rate_preset"] = hyper_rate_preset
        from .recipes import LR_DECAY_FACTORS

        for value_key, selector in (
            ("lr_decay", rate_preset),
            ("hypernetwork_lr_decay", hyper_rate_preset),
        ):
            value = self.advanced_fields[value_key]
            caption = advanced_form.labelForField(value).text()
            row_index, _ = advanced_form.getWidgetPosition(value)
            removed = advanced_form.takeRow(value)
            if removed.labelItem:
                removed.labelItem.widget().hide()
                removed.labelItem.widget().deleteLater()
            pair = QWidget()
            pair.setObjectName("rateCadenceRow")
            pair.setStyleSheet("QWidget#rateCadenceRow { background: transparent; }")
            pair_layout = QHBoxLayout(pair)
            pair_layout.setContentsMargins(0, 0, 0, 0)
            pair_layout.setSpacing(10)
            factor = QComboBox()
            factor.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
            factor.setMinimumContentsLength(6)
            factor.setMinimumWidth(120)
            factor.setToolTip(
                "Decay speed. The learning-rate multiplier is the decay value raised to this power."
            )
            for speed in LR_DECAY_FACTORS:
                factor.addItem("x" + value.locale().toString(float(speed), "g", 6), speed)
            factor.setCurrentIndex(factor.findData(1))
            self.advanced_fields[value_key + "_factor"] = factor
            factor.currentIndexChanged.connect(
                lambda _index, key=value_key: self._update_decay_exponent(key)
            )
            factor.currentIndexChanged.connect(self.save_training_numeric_preferences)
            pair_layout.addWidget(value)
            pair_layout.addWidget(factor)
            pair_layout.addWidget(selector)
            pair_layout.addStretch(1)
            advanced_form.insertRow(row_index, caption, pair)
            if value_key == "hypernetwork_lr_decay":
                self.hypernetwork_rate_row = pair
        rate_preset.activated.connect(self.save_preferences)
        hyper_rate_preset.activated.connect(self.save_preferences)
        self.rate_preview = label("", "muted")
        self.rate_preview.setWordWrap(True)
        advanced_form.addRow(self.rate_preview)
        self.preset_description = label("", "muted")
        advanced_form.addRow(self.preset_description)
        self.advanced_fields["hypernetwork_learning_rate"].setToolTip(
            "Independent learning rate for the knob-to-weight network. Choose its own cadence beside Hypernetwork LR Decay. Parametric training only."
        )
        self.advanced_fields["learning_rate"].setToolTip(
            "Learning rate for the base audio-network weights."
        )
        clipping = QCheckBox("Gradient clipping")
        self.advanced_fields["gradient_clipping"] = clipping
        advanced_form.addRow(clipping)
        limit = QDoubleSpinBox()
        limit.setDecimals(6)
        limit.setRange(0.000001, 1000000)
        limit.setValue(1.0)
        limit.setToolTip("Maximum gradient norm. Applied before each optimizer update.")
        self.advanced_fields["gradient_clip_val"] = limit
        advanced_form.addRow("Maximum gradient norm", limit)
        clipping.toggled.connect(limit.setEnabled)
        clipping.toggled.connect(self.save_preferences)
        nonfinite = QCheckBox("Check NaN/Inf gradients")
        nonfinite.setToolTip(
            "Skip an optimizer update if any gradient is NaN or infinite. Disabling this removes the scan overhead."
        )
        self.advanced_fields["check_nonfinite_gradients"] = nonfinite
        advanced_form.addRow(nonfinite)
        nonfinite.toggled.connect(self.save_preferences)
        benchmark = QCheckBox("cuDNN benchmark (CUDA)")
        benchmark.setToolTip(
            "Benchmark convolution algorithms for speed. Disabling it stabilizes algorithm selection, but is not sufficient for fully deterministic training. Applies to new training instances."
        )
        benchmark.setChecked(True)
        self.advanced_fields["cudnn_benchmark"] = benchmark
        advanced_form.addRow(benchmark)
        benchmark.toggled.connect(self.save_preferences)
        deterministic = QCheckBox("Deterministic training")
        deterministic.setToolTip(
            "Use a fixed seed for the initial weights and per-epoch batch order without changing native compute settings. Repeatability requires the same hardware, software, driver and optimization profile; bitwise equality is not guaranteed across configurations."
        )
        self.advanced_fields["deterministic_training"] = deterministic
        advanced_form.addRow(deterministic)
        # A QSpinBox is signed 32-bit; zero-decimal QDoubleSpinBox can represent
        # the full unsigned 32-bit range used by the automatic seed generator exactly.
        training_seed = QDoubleSpinBox()
        training_seed.setDecimals(0)
        training_seed.setRange(0, 0xffffffff)
        training_seed.setSingleStep(1)
        training_seed.setKeyboardTracking(False)
        training_seed.setToolTip(
            "Seed for the initial weights and per-epoch batch order. Applies to new training instances only. "
            "When deterministic training is off, a fresh random seed is selected automatically."
        )
        self.advanced_fields["training_seed"] = training_seed
        advanced_form.addRow("Training seed", training_seed)
        advanced_form.setRowVisible(training_seed, False)
        training_seed.valueChanged.connect(self.save_preferences)
        deterministic.toggled.connect(self._deterministic_changed)
        cpu_residual = QCheckBox("MRSTFT residual FFT (experimental - significantly slows down training)")
        cpu_residual.setToolTip(
            "Fast CPU only. Uses native AudioFFT or PFFFT to transform the prediction error "
            "and reuse cached target spectra, improving numerical accuracy near convergence. "
            "May use more RAM and significantly slow training. Off by default; has no effect with NumPy."
        )
        self.advanced_fields["fast_cpu_mrstft_residual"] = cpu_residual
        advanced_form.addRow(cpu_residual)
        cpu_residual.toggled.connect(self.save_preferences)

        def refresh_cpu_residual(*_):
            cpu_residual.setEnabled(self.advanced_fields["fit_mrstft"].isChecked())

        self.advanced_fields["fit_mrstft"].toggled.connect(refresh_cpu_residual)
        threads = QSpinBox()
        threads.setRange(0, 256)
        threads.setSpecialValueText("Automatic")
        threads.setFixedWidth(260)
        threads.setToolTip("Automatic uses up to 8 host workers for Vulkan or 32 physical CPU workers for CPU training, limited by batch size. Fixed-seed training uses the same worker selection as random-seed training.")
        self.advanced_fields["fast_cpu_threads"] = threads
        advanced_form.addRow("Training threads", threads)
        profile = QCheckBox("Enable performance profiling")
        profile.setToolTip("Write per-epoch timing statistics to the training log and fast-cpu-profile.jsonl.")
        self.advanced_fields["fast_cpu_profile"] = profile
        advanced_form.addRow(profile)
        profile.toggled.connect(self.save_preferences)
        half = QCheckBox("16-bit GPU training")
        half.setToolTip(
            "Vulkan only. Stores resident training audio and intermediate activations in FP16, and layer gradients in BF16. "
            "On compatible GPUs, parts of A2 Full also use packed FP16 arithmetic. "
            "Weights and optimizer state remain FP32. When off, resident audio also stays FP32. Results may differ from FP32."
        )
        self.advanced_fields["fast_cpu_vulkan_16bit"] = half
        advanced_form.addRow(half)
        half.toggled.connect(self.save_preferences)
        residual = QCheckBox("MRSTFT residual FFT (experimental - significantly slows down training)")
        residual.setToolTip(
            "Vulkan only. Precalculates target spectra in double precision and uses the FFT of the "
            "prediction error to improve numerical accuracy near convergence. Uses an adaptive GPU cache "
            "with resident offset lookup. Off by default: measured significantly slower; only affects GPU MRSTFT."
        )
        self.advanced_fields["fast_cpu_vulkan_mrstft_residual"] = residual
        advanced_form.addRow(residual)
        residual.toggled.connect(self.save_preferences)
        self.advanced_fields["fit_mrstft"].toggled.connect(residual.setEnabled)
        for key, title, hint in (
            ("fast_cpu_vulkan_async_validation", "Asynchronous CPU ESR (experimental)",
             "Calculate Validation ESR and Train ESR on the CPU while the GPU trains the next epoch. "
             "Uses a separate epoch snapshot and CPU threads. On by default for static training. Automatically falls back to GPU ESR if faster; periodically rechecks CPU overlap. May change ESR slightly."),
        ):
            option = QCheckBox(title)
            option.setToolTip(hint)
            self.advanced_fields[key] = option
            advanced_form.addRow(option)
            option.toggled.connect(self.save_preferences)
        for key in ("fast_cpu_mrstft_residual", "fast_cpu_threads", "fast_cpu_profile", "fast_cpu_vulkan_16bit",
                    "fast_cpu_vulkan_mrstft_residual", "fast_cpu_vulkan_async_validation"):
            advanced_form.setRowVisible(self.advanced_fields[key], False)
        weight_mode = QComboBox()
        weight_mode.addItem("Full", "full")
        weight_mode.addItem("Low rank", "low_rank")
        weight_mode.setToolTip(
            "How knob-dependent weight deltas are generated. Independent of Full/Lite audio size."
        )
        self.advanced_fields["hypernetwork_mode"] = weight_mode
        advanced_form.addRow("Hypernetwork weight mode", weight_mode)
        for key, caption, lower, upper, value, hint in (
            ("hypernetwork_hidden_size", "Hypernetwork hidden size", 1, 4096, 16,
             "Neurons in each hidden hypernetwork layer. Used by the HyperWavenet A2 submodel architecture."),
            ("hypernetwork_hidden_layers", "Hypernetwork hidden layers", 0, 16, 1,
             "Number of hidden hypernetwork layers. Zero uses a linear map with no hidden layers."),
        ):
            field = QSpinBox()
            field.setRange(lower, upper)
            field.setMinimumWidth(120)
            field.setValue(value)
            field.setToolTip(hint)
            self.advanced_fields[key] = field
            advanced_form.addRow(caption, field)
            field.valueChanged.connect(lambda *_: self.refresh_hypernetwork_controls())
        rank = QSpinBox()
        rank.setRange(1, 8)
        from .recipes import DEFAULT_HYPERNETWORK_RANK

        rank.setValue(DEFAULT_HYPERNETWORK_RANK)
        rank.setMinimumWidth(100)
        rank.setToolTip(
            "Rank of generated matrix deltas, from 1 to 8. Effective rank is also limited by each matrix's dimensions."
        )
        self.advanced_fields["hypernetwork_rank"] = rank
        advanced_form.addRow("Rank", rank)
        advanced_form.setRowVisible(rank, False)
        dilated = QCheckBox("Condition dilated convolution kernels on knobs")
        dilated.setToolTip(
            "When disabled, dilated convolution kernel weights remain trainable and shared across settings. Their biases may still be conditioned."
        )
        self.advanced_fields["condition_dilated_convolutions"] = dilated
        advanced_form.addRow(dilated)
        reduction = QComboBox()
        reduction.addItem("Sum", "sum")
        reduction.addItem("Mean", "mean")
        reduction.setToolTip(
            "Changes how Full/Lite training losses are combined before backpropagation, not the definition of validation ESR."
        )
        self.advanced_fields["branch_loss_reduction"] = reduction
        advanced_form.addRow("Full/Lite loss reduction", reduction)
        for field, signal in (
            (weight_mode, weight_mode.currentIndexChanged),
            (dilated, dilated.toggled),
            (reduction, reduction.currentIndexChanged),
        ):
            signal.connect(self.save_preferences)
            signal.connect(lambda *_: self.refresh_hypernetwork_controls())
        self.advanced_fields["lr_decay"].setToolTip(
            "Exponential learning-rate multiplier after each epoch."
        )
        self.advanced_fields["ny"].setToolTip(
            "Number of training output samples per window. Validation keeps its independent window."
        )
        synthetic_reference = QCheckBox("Use -18 dBFS RMS reference for synthetic Mute captures")
        synthetic_reference.setChecked(False)
        synthetic_reference.setToolTip(
            "Checked: silence remains literal zero but its RMS normalization factor "
            "is unity (-18 dBFS reference). Unchecked: use the measured zero "
            "power and global -58 dBFS floor."
        )
        self.advanced_fields["synthetic_mute_reference_rms"] = synthetic_reference
        advanced_form.addRow(synthetic_reference)
        synthetic_reference.toggled.connect(self.save_preferences)
        for field in self.advanced_fields.values():
            if isinstance(field, (QSpinBox, QDoubleSpinBox)):
                field.valueChanged.connect(self.save_training_numeric_preferences)
        rank.valueChanged.connect(lambda *_: self.refresh_hypernetwork_controls())
        self.build_training_presets(advanced_form)
        box.addWidget(self.advanced_panel)
        self.advanced_panel.hide()
        self.native_advanced_panel = QWidget()
        native_form = QFormLayout(self.native_advanced_panel)
        native_form.addRow(QLabel("Adam · waveform MSE · best Full validation ESR"))
        self.native_controls = {}
        for key, caption, source in (
            ("batch", "Batch Size", self.batch_size),
            ("ny", "NY (samples)", self.advanced_fields["ny"]),
            ("lr", "Audio learning rate", self.advanced_fields["learning_rate"]),
        ):
            field = type(source)()
            if isinstance(field, QDoubleSpinBox):
                field.setDecimals(source.decimals())
                field.setSingleStep(source.singleStep())
            field.setRange(source.minimum(), source.maximum())
            field.setValue(source.value())
            field.valueChanged.connect(source.setValue)
            source.valueChanged.connect(field.setValue)
            native_form.addRow(caption, field)
            self.native_controls[key] = (field, source)
        box.addWidget(self.native_advanced_panel)
        self.native_advanced_panel.hide()
        self.advanced_toggle.toggled.connect(self._refresh_engine_settings)
        self.accelerator.currentIndexChanged.connect(self._refresh_engine_settings)
        self.advanced_toggle.toggled.connect(
            lambda expanded: self.advanced_toggle.setArrowType(
                Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow
            )
        )
        box.addWidget(
            label(
                "Full and Lite are trained together. Pause stops at the next batch boundary; resume restarts the interrupted epoch from its last complete checkpoint.",
                "muted",
            )
        )
        layout.addWidget(self.metadata_card)
        layout.addWidget(self.training_settings)
        self.train_button = button("Add to queue", lambda: self.start_training(), True)
        self._partial_capture_click = _DisabledButtonTestClick(
            self.train_button, lambda: self.start_training(allow_partial=True)
        )
        self.train_button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.train_button.hide()
        self.epochs.valueChanged.connect(self.save_training_numeric_preferences)
        self.batch_size.valueChanged.connect(self.save_training_numeric_preferences)
        self.accelerator.currentIndexChanged.connect(self.save_preferences)

    def _queue(self, layout):
        layout.setSpacing(8)
        layout.addWidget(label("Training queue", "title"))
        layout.addWidget(
            label(
                "Each row is an independent training instance. All rows can be reordered; the waiting jobs follow that order; removing a row keeps its models and checkpoints on disk.",
                "muted",
            )
        )
        self.queue_run_row = QHBoxLayout()
        layout.addLayout(self.queue_run_row)
        self.queue_table = QTableWidget(0, 9)
        corner = self.queue_table.findChild(QAbstractButton)
        if corner:
            corner.setText("#")
        self.queue_table.setHorizontalHeaderLabels(
            [
                "Name",
                "Project",
                "Type",
                "Device",
                "Status",
                "Epoch",
                "ESR (Validation/Train)",
                "Created",
                "Completed",
            ]
        )
        self.queue_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.queue_table.setSelectionMode(
            QAbstractItemView.SelectionMode.ExtendedSelection
        )
        self.queue_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.queue_table.setItemDelegate(PreserveSelectionTextDelegate(self.queue_table))
        # ResizeToContents was introduced after 0.7.3 and makes each
        # 600-ms queue refresh recalculate every item's width on the GUI thread.
        # Fixed initial widths (still manually resizable) avoid the stall.
        self.queue_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Interactive
        )
        self.queue_table.horizontalHeader().setStretchLastSection(False)
        self.queue_table.horizontalHeader().setSectionsMovable(True)
        self.queue_table.setMinimumHeight(100)
        self.queue_table.setMaximumHeight(16777215)
        for column, width in enumerate((160, 120, 85, 85, 105, 75, 170, 140, 140)):
            self.queue_table.setColumnWidth(column, width)
        self._expanded_static_jobs = set()
        self.queue_table.itemDoubleClicked.connect(self.toggle_static_queue_batch)
        self.queue_table.itemSelectionChanged.connect(self.select_queue_job)
        self.queue_table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.queue_table.customContextMenuRequested.connect(self.show_queue_context_menu)
        layout.addWidget(self.queue_table, 1)
        actions = QHBoxLayout()
        self.resume_button = button("Resume", self.resume_training)
        self.retrain_button = button("Retrain", self.retrain_training)
        self.job_up = button("Move up", lambda: self.move_job(-1))
        self.job_down = button("Move down", lambda: self.move_job(1))
        self.remove_job_button = button("Remove from queue", self.remove_job)
        self.capture_round_button = button(
            "Capture next active-learning round", self.open_capture_round
        )
        for widget in (self.job_up, self.job_down, self.remove_job_button):
            actions.addWidget(widget)
        layout.addLayout(actions)
        secondary_actions = QHBoxLayout()

        secondary_actions.addWidget(self.capture_round_button)
        layout.addLayout(secondary_actions)
        self.resume_options_widget = QWidget()
        resume_options = QHBoxLayout(self.resume_options_widget)
        resume_options.setContentsMargins(0, 0, 0, 0)
        self.resume_batch_size = QSpinBox()
        self.resume_batch_size.setRange(1, 128)
        self.resume_device = QComboBox()
        for device_label, device in (("Auto", "auto"), ("GPU", "gpu"), ("CPU", "cpu"),
                              ("Kaggle", "kaggle"), ("Colab", "colab_auto")):
            self.resume_device.addItem(device_label, device)
        resume_options.addWidget(label("Resume batch size"))
        resume_options.addWidget(self.resume_batch_size)
        resume_options.addWidget(label("Device"))
        resume_options.addWidget(self.resume_device)
        resume_options.addStretch()
        self.resume_options_widget.hide()
        self.training_status = label("Add training from a project to begin.", "muted")
        layout.addWidget(self.training_status)
        grid = QGridLayout()
        self.metrics = {}
        self.queue_metric_cards = []
        for index, (name, text) in enumerate(
            (
                ("epoch", "EPOCH"),
                ("esr", "BEST VALIDATION ESR"),
                ("train_esr", "BEST TRAIN ESR"),
                ("speed_avg", "SPEED AVG"),
                ("elapsed", "ELAPSED"),
                ("eta", "REMAINING"),
            )
        ):
            frame, metric_layout = card(text)
            metric_layout.setContentsMargins(12, 6, 12, 6)
            metric_layout.setSpacing(4)
            metric = label("—", "metric")
            metric.setStyleSheet("font-size: 22px;")
            metric_layout.addWidget(metric)
            self.metrics[name] = metric
            self.queue_metric_cards.append(frame)
            grid.addWidget(frame, 0, index)
        layout.addLayout(grid)
        self.train_progress = QProgressBar()
        self.train_progress.setRange(0, 1000)
        layout.addWidget(self.train_progress)
        row = self.queue_run_row
        self.queue_start_button = button("Start queue", self.run_queue, True)
        self.pause_button = button("Pause selected training", self.pause_training)
        self.stop_button = button("Cancel selected training", self.stop_training)
        self.models_button = button("Open model folder", self.open_models)
        row.addWidget(self.queue_start_button)
        row.addStretch()
        row.addWidget(self.pause_button)
        row.addWidget(self.stop_button)
        row.addWidget(self.resume_button)
        row.addWidget(self.retrain_button)
        self.export_best_button = button("Export best model", self.export_best_model)
        row.addWidget(self.export_best_button)
        actions.addWidget(self.models_button)
        self.open_remote_button = button("Open remote notebook", self.open_remote_notebook)
        self.open_remote_button.hide()
        actions.addWidget(self.open_remote_button)
        self.export_status = label("", "muted")
        layout.addWidget(self.export_status)
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.details.setMinimumHeight(180)
        from .esr_chart import ESRCharts

        self.esr_chart = ESRCharts()
        for chart in self.esr_chart.charts.values():
            chart.setMinimumHeight(160)
            chart.setMaximumHeight(16777215)
        self.training_tabs = self.esr_chart
        self.training_tabs.addTab(self.details, "Training log")
        layout.addWidget(self.training_tabs, 1)

    def _refresh_local_training_devices(self):
        from . import gpugrad_model
        from .fast_cpu_model import available as native_available

        choices = (
            ("gpu", gpugrad_model.gpu_available(),
             "Train on this computer's GPU (cpugrad/Vulkan).",
             "GPU training engine unavailable on this installation or processor."),
            ("cpu", gpugrad_model.cpu_available() or native_available(),
             "Train on this computer's CPU (cpugrad).",
             "CPU training engine unavailable on this installation or processor."),
        )
        for device, available, tooltip, unavailable in choices:
            item = self.accelerator.model().item(self.accelerator.findData(device))
            item.setEnabled(available)
            item.setToolTip(tooltip if available else unavailable)

    def _refresh_engine_settings(self, *_):
        device = self.accelerator.currentData()
        cloud = device in CLOUD_TRAINING_DEVICES
        native = True  # GPU/CPU/Kaggle/Colab all run the cpugrad backend
        self.cloud_engine_form.setRowVisible(self.cloud_training_engine, False)
        self.kaggle_account_button.setVisible(device == "kaggle")
        self.colab_account_button.setVisible(device == "colab_auto")
        expanded = self.advanced_toggle.isChecked()
        self.advanced_panel.setVisible(expanded)
        self.native_advanced_panel.hide()
        # cuDNN benchmark is a retired PyTorch/CUDA setting: kept in saved
        # options for fingerprint compatibility, never shown or applied.
        self.advanced_panel.layout().setRowVisible(
            self.advanced_fields["cudnn_benchmark"], False)
        self.advanced_panel.layout().setRowVisible(self.advanced_fields["deterministic_training"], True)
        self.advanced_panel.layout().setRowVisible(self.advanced_fields["training_seed"],
            self.advanced_fields["deterministic_training"].isChecked())
        self.advanced_panel.layout().setRowVisible(self.advanced_fields["snr_weighted_loss_normalization"], True)
        for key in ("fast_cpu_threads", "fast_cpu_profile"):
            self.advanced_panel.layout().setRowVisible(self.advanced_fields[key], native)
        local_device = device
        if device == "auto":
            from .fast_cpu_options import resolve_automatic_device
            preferences = self.workspace.preferences if self.workspace is not None else None
            local_device = resolve_automatic_device(preferences)
        self.advanced_panel.layout().setRowVisible(self.advanced_fields["fast_cpu_mrstft_residual"], local_device == "cpu")
        vulkan = local_device == "gpu" or cloud
        for key in ("fast_cpu_vulkan_16bit", "fast_cpu_vulkan_mrstft_residual",
                    "fast_cpu_vulkan_async_validation"):
            self.advanced_panel.layout().setRowVisible(self.advanced_fields[key], vulkan)
        self.advanced_fields["fast_cpu_threads"].setEnabled(True)
        self.refresh_checkpoint_controls()

    def _deterministic_changed(self, enabled):
        benchmark = self.advanced_fields["cudnn_benchmark"]
        if enabled:
            benchmark.blockSignals(True)
            benchmark.setChecked(False)
            benchmark.blockSignals(False)
        benchmark.setEnabled(not enabled)
        self.advanced_panel.layout().setRowVisible(self.advanced_fields["training_seed"], enabled)
        self.advanced_fields["fast_cpu_threads"].setEnabled(True)
        self.save_preferences()

    def _update_decay_exponent(self, key):
        speed = self.advanced_fields[key + "_factor"].currentData()
        field = self.advanced_fields[key]
        exponent = field.locale().toString(float(speed), "g", 6)
        exponent = exponent.translate(str.maketrans("0123456789.,", "⁰¹²³⁴⁵⁶⁷⁸⁹·⸴"))
        field.setSuffix("" if speed == 1 else exponent)

    def load_advanced_options(self, kind=None):
        from .cadences import editable_cadences

        options = editable_cadences(
            self.workspace, self.workspace.training_options(kind)
        )
        for key, field in self.advanced_fields.items():
            field.blockSignals(True)
            if isinstance(field, QComboBox):
                value = options.get(key, 1) if key.endswith("_decay_factor") else options[key]
                if key == "hypernetwork_activation" and value == "default":
                    from .recipes import legacy_hypernetwork_activation
                    value = legacy_hypernetwork_activation(options["hypernetwork_recipe"])
                field.setCurrentIndex(max(0, field.findData(value)))
            elif isinstance(field, QCheckBox):
                field.setChecked(options[key])
            else:
                field.setValue(options[key])
            field.blockSignals(False)
        for key in ("lr_decay", "hypernetwork_lr_decay"):
            self._update_decay_exponent(key)
        self.advanced_fields["mrstft_weight"].setEnabled(options["fit_mrstft"])
        self.advanced_fields["mrstft_floor_dbfs"].setEnabled(options["fit_mrstft"])
        self.advanced_fields["mrstft_spectral_convergence"].setEnabled(options["fit_mrstft"])
        self.advanced_fields["fast_cpu_vulkan_mrstft_residual"].setEnabled(options["fit_mrstft"])
        self.advanced_fields["fast_cpu_mrstft_residual"].setEnabled(
            options["fit_mrstft"])
        self.advanced_fields["gradient_clip_val"].setEnabled(
            options["gradient_clipping"]
        )
        parametric = (
            kind or self.workspace.preferences["capture_type"]
        ) == "parametric"
        self.refresh_loss_normalization_controls(parametric)
        ir = self.advanced_fields["trainable_ir_taps"]
        self.advanced_panel.layout().setRowVisible(ir, not parametric)
        ir.setEnabled(not parametric)
        self.advanced_fields["hypernetwork_recipe"].setEnabled(parametric)
        self.advanced_fields["hypernetwork_learning_rate"].setEnabled(parametric)
        self.advanced_fields["cudnn_benchmark"].setEnabled(
            not options["deterministic_training"]
        )
        if options["deterministic_training"]:
            field = self.advanced_fields["cudnn_benchmark"]
            field.blockSignals(True)
            field.setChecked(False)
            field.blockSignals(False)
        self.advanced_panel.layout().setRowVisible(self.advanced_fields["training_seed"],
            options["deterministic_training"])
        self.advanced_fields["fast_cpu_threads"].setEnabled(True)
        self.refresh_hypernetwork_controls(kind)
        self.refresh_checkpoint_controls()
        self.refresh_rate_preview(kind)
        self.refresh_training_presets(kind=kind)

    def _waveform_loss_changed(self, *_):
        from .recipes import default_parametric_weight_decay

        if self.capture_kind.currentData() == "parametric":
            mode = self.advanced_fields["waveform_loss"].currentData()
            field = self.advanced_fields["weight_decay"]
            with QSignalBlocker(field):
                field.setValue(default_parametric_weight_decay(mode))
        self.save_preferences()
        self.refresh_loss_normalization_controls()

    def refresh_loss_normalization_controls(self, parametric=None):
        from nam.models.losses import DUAL_FILE_ESR_MODES, RMS_LEVEL_LOSS_MODE

        if parametric is None:
            parametric = self.capture_kind.currentData() == "parametric"
        rms = self.advanced_fields["rms_loss_normalization"]
        waveform_loss = self.advanced_fields["waveform_loss"]
        threshold = self.advanced_fields["segment_esr_min_rms_dbfs"]
        exponent = self.advanced_fields["rms_loss_normalization_exponent"]
        mute_reference = self.advanced_fields["synthetic_mute_reference_rms"]
        form = self.advanced_panel.layout()
        esr = parametric and waveform_loss.currentData() == "segment_esr"
        dual = parametric and waveform_loss.currentData() in DUAL_FILE_ESR_MODES
        level = parametric and waveform_loss.currentData() == RMS_LEVEL_LOSS_MODE
        capture_rms = parametric and not (esr or dual)
        for key in ("dual_pre_emphasis", "dual_raw_weight", "dual_floor_db", "waveform_loss_scale"):
            field = self.advanced_fields[key]
            form.setRowVisible(field, dual)
            field.setEnabled(dual)
        for key in ("rms_level_weight", "rms_level_min_rms_dbfs"):
            field = self.advanced_fields[key]
            form.setRowVisible(field, level)
            field.setEnabled(level)
        form.setRowVisible(waveform_loss, parametric)
        form.setRowVisible(threshold, esr)
        form.setRowVisible(rms, not (esr or dual))
        form.setRowVisible(exponent, capture_rms)
        form.setRowVisible(mute_reference, capture_rms)
        mute_weight = self.advanced_fields["synthetic_mute_loss_weight"]
        form.setRowVisible(mute_weight, parametric)
        mute_weight.setEnabled(parametric)
        mute_normalized = self.advanced_fields["synthetic_mute_loss_normalized"]
        form.setRowVisible(mute_normalized, esr or dual)
        mute_normalized.setEnabled(esr or dual)
        threshold.setEnabled(esr)
        rms.setEnabled(capture_rms)
        mute_reference.setEnabled(capture_rms)
        self.advanced_fields["snr_weighted_loss_normalization"].setEnabled(
            parametric
        )
        exponent.setEnabled(capture_rms and rms.isChecked())

    def checkpoint_method_changed(self, *_):
        method = self.advanced_fields["checkpoint_method"].currentData()
        interval = self.advanced_fields["train_esr_every"]
        previous = interval.blockSignals(True)
        interval.setValue(1)
        interval.blockSignals(previous)
        self.save_preferences()
        self.refresh_checkpoint_controls()

    def refresh_checkpoint_controls(self, *_):
        if not self.workspace:
            return
        # The combo already reflects the new mode while save_preferences is
        # still switching away from the previous workspace capture type.
        parametric = self.capture_kind.currentData() == "parametric"
        method = self.advanced_fields["checkpoint_method"].currentData()
        form = self.advanced_panel.layout()
        form.setRowVisible(self.advanced_fields["checkpoint_method"], parametric)
        form.setRowVisible(
            self.advanced_fields["checkpoint_alpha"],
            parametric and method == "combined",
        )
        form.setRowVisible(self.advanced_fields["train_esr_every"], parametric)
        self.advanced_fields["train_esr_every"].setEnabled(parametric and method == "validation")
        self.advanced_fields["checkpoint_method"].setEnabled(parametric)
        self.advanced_fields["checkpoint_alpha"].setEnabled(
            parametric and method == "combined"
        )

    def apply_rate_preset(self, *_):
        self.save_preferences()

    def apply_hypernetwork_rate_preset(self, *_):
        self.save_preferences()

    def refresh_rate_preview(self, kind=None):
        if not self.workspace:
            return
        parametric = (
            kind or self.workspace.preferences["capture_type"]
        ) == "parametric"
        scheduler = self.advanced_fields["learning_rate_scheduler"].currentData()
        self.advanced_panel.layout().setRowVisible(self.advanced_fields["capture_combinations_per_batch"], parametric)
        self.advanced_panel.layout().setRowVisible(self.advanced_fields["final_learning_rate_percent"],
                                                   scheduler in ("adaptive_exponential", "cosine"))
        self.advanced_panel.layout().setRowVisible(self.advanced_fields["learning_rate_warmup_percent"],
                                                   scheduler in ("adaptive_exponential", "cosine"))
        if scheduler != "exponential":
            for key in ("rate_preset", "hypernetwork_rate_preset", "lr_decay", "hypernetwork_lr_decay",
                        "lr_decay_factor", "hypernetwork_lr_decay_factor"):
                self.advanced_fields[key].setEnabled(False)
            factor = 1. if scheduler == "constant" else self.advanced_fields["final_learning_rate_percent"].value()/100.
            audio = self.advanced_fields["learning_rate"].value()
            hyper = self.advanced_fields["hypernetwork_learning_rate"].value()
            self.rate_preview.setText(f"Final planned update: audio LR {audio*factor:.3e}"
                + (f", hypernetwork LR {hyper*factor:.3e}" if parametric else ""))
            self.rate_preview.setVisible(True)
            return
        self.advanced_fields["lr_decay_factor"].setEnabled(True)
        self.advanced_fields["hypernetwork_lr_decay_factor"].setEnabled(parametric)
        self.advanced_fields["rate_preset"].setEnabled(parametric)
        hyper_preset = self.advanced_fields["hypernetwork_rate_preset"].currentData()
        self.advanced_fields["hypernetwork_rate_preset"].setEnabled(parametric)
        self.advanced_fields["hypernetwork_lr_decay"].setEnabled(parametric)
        matched = parametric and self.advanced_fields["rate_preset"].currentData() in (
            "a2_updates",
            "a2_controls",
            "a2_slow",
            "a2_dataset",
            "a2_dataset_sqrt",
            "fixed_1000",
        )
        self.advanced_fields["lr_decay"].setEnabled(True)
        self.advanced_fields["lr_decay"].setToolTip(
            "Editable learning-rate multiplier applied at each reduction of the selected cadence."
            if matched
            else "Exponential learning-rate multiplier after each epoch."
        )
        if parametric and (hyper_preset != "follow" or self.advanced_fields["rate_preset"].currentData() == "fixed_1000"):
            self.rate_preview.setVisible(True)
            try:
                from .recipes import workspace_group_schedules

                from .cadences import editable_cadences

                schedules = workspace_group_schedules(
                    self.workspace,
                    editable_cadences(
                        self.workspace, self.workspace.training_options()
                    ),
                )
                descriptions = []
                for name, schedule in schedules.items():
                    unit = (
                        "epochs"
                        if schedule["interval"] == "epoch"
                        else "optimizer updates on average"
                    )
                    field_name = (
                        "rate_preset" if name == "audio" else "hypernetwork_rate_preset"
                    )
                    preset_name = self.advanced_fields[field_name].currentText()
                    accounting = (
                        f" Dataset: {schedule['steps_per_epoch']} complete updates/epoch; "
                        f"A2 reference: {schedule['reference_steps']}; ratio {schedule['dataset_reference_ratio']:.8g}."
                        if "dataset_reference_ratio" in schedule
                        else ""
                    )
                    descriptions.append(
                        f"{name.title()}: {preset_name}; multiply LR by {schedule['gamma']:.9g} every {schedule['step_size']:.8g} {unit}. Initial LR {schedule['initial_learning_rate']:.3e}; final LR {schedule['final_learning_rate']:.3e} after {self.workspace.preferences['epochs']} epochs.{accounting}"
                    )
                self.rate_preview.setText(
                    "Independent LR schedules.\n" + "\n".join(descriptions)
                )
            except (ValueError, OSError, RuntimeError) as error:
                self.rate_preview.setText(f"LR cadence preview unavailable: {error}")
            return
        self.rate_preview.setVisible(matched)
        if not matched:
            if self.advanced_fields["lr_decay_factor"].currentData() != 1:
                from .recipes import effective_lr_decay

                gamma = effective_lr_decay(self.workspace.training_options())
                self.rate_preview.setText(f"Effective LR multiplier per epoch: {gamma:.9g}")
                self.rate_preview.setVisible(True)
            return
        try:
            from .recipes import workspace_update_schedule

            schedule = workspace_update_schedule(self.workspace)
            formula = {
                "a2_updates": "original A2 update cadence",
                "a2_controls": "knobs × 2^switches",
                "a2_slow": "(knobs × 2^switches) / √2",
                "a2_dataset": "dataset updates / reference updates",
                "a2_dataset_sqrt": "√(dataset updates / reference updates)",
            }[self.advanced_fields["rate_preset"].currentData()]
            self.rate_preview.setText(
                f"A2 reference: {schedule['reference_steps']} updates/epoch (standard input, batch 16, NY 8192). "
                f"This plan: {schedule['steps_per_epoch']} updates/epoch, {schedule['training_seconds']:.1f} s of training audio.\n"
                f"Cadence multiplier: {schedule['cadence_multiplier']:g}× "
                f"({formula}). "
                f"Multiply LR by {schedule['reference_gamma']:.9g} every {schedule['decay_steps']:.8g} optimizer updates on average; average equivalent per epoch: {schedule['gamma_epoch']:.6g}. "
                f"After {self.workspace.preferences['epochs']} epochs: LR {schedule['final_learning_rate']:.3e}, "
                f"hypernetwork LR {schedule['final_hypernetwork_learning_rate']:.3e} "
                f"({schedule['reductions']} LR reductions; {schedule['equivalent_a2_epochs']:.1f} reference A2 epochs of updates). "
                "Initial rates remain editable. Matching cadence does not select the training duration or guarantee convergence."
            )
        except (ValueError, OSError, RuntimeError) as error:
            self.rate_preview.setText(f"A2 cadence preview unavailable: {error}")

    def refresh_hypernetwork_controls(self, kind=None):
        if not self.workspace:
            return
        parametric = (
            kind or self.workspace.preferences["capture_type"]
        ) == "parametric"
        for key in (
            "hypernetwork_recipe",
            "hypernetwork_learning_rate",
            "hypernetwork_rate_preset",
            "hypernetwork_lr_decay",
            "hypernetwork_mode",
            "condition_dilated_convolutions",
            "branch_loss_reduction",
        ):
            if key in ("hypernetwork_lr_decay", "hypernetwork_rate_preset"):
                continue
            self.advanced_panel.layout().setRowVisible(
                self.advanced_fields[key], parametric
            )
        self.advanced_panel.layout().setRowVisible(
            self.hypernetwork_rate_row, parametric
        )
        from .recipes import FILM_PRESETS

        film = FILM_PRESETS.get(self.advanced_fields["hypernetwork_recipe"].currentData())
        self.advanced_panel.layout().setRowVisible(self.advanced_fields["hypernetwork_activation"], parametric and film != "linear")
        self.advanced_fields["hypernetwork_activation"].setEnabled(parametric and (film == "neural" or (film is None and self.advanced_fields["hypernetwork_hidden_layers"].value() > 0)))
        self.advanced_panel.layout().setRowVisible(self.advanced_fields["hypernetwork_mode"], parametric and film is None)
        for key in ("hypernetwork_mode", "condition_dilated_convolutions"):
            self.advanced_fields[key].setEnabled(parametric and film is None)
        for key in ("hypernetwork_hidden_size", "hypernetwork_hidden_layers"):
            self.advanced_panel.layout().setRowVisible(self.advanced_fields[key], parametric and film is None)
            self.advanced_fields[key].setEnabled(parametric and film is None)
        self.advanced_fields["hypernetwork_hidden_size"].setEnabled(
            parametric and film is None and self.advanced_fields["hypernetwork_hidden_layers"].value() > 0)
        self.advanced_fields["branch_loss_reduction"].setEnabled(parametric)
        self.preset_description.setVisible(parametric)
        low_rank = self.advanced_fields["hypernetwork_mode"].currentData() == "low_rank"
        rank = self.advanced_fields["hypernetwork_rank"]
        show_rank = parametric and low_rank and film is None
        self.advanced_panel.layout().setRowVisible(rank, show_rank)
        rank.setEnabled(show_rank)
        mode = (
            f"low rank (rank {rank.value()})"
            if low_rank
            else "full"
        )
        kernels = (
            "conditioned"
            if self.advanced_fields["condition_dilated_convolutions"].isChecked()
            else "shared"
        )
        reduction = self.advanced_fields["branch_loss_reduction"].currentData()
        if film is not None:
            self.preset_description.setText(
                f"{film.capitalize()} FiLM; shared A2 weights; Full/Lite loss: {reduction}."
            )
            return
        self.preset_description.setText(
            f"Weight deltas: {mode}; dilated kernels: {kernels}; Full/Lite loss: {reduction}."
            if parametric
            else "Static A2 training; hypernetwork settings are not used."
        )

    def apply_training_preset(self, *_):
        if (
            not self.workspace
            or self.workspace.preferences["capture_type"] != "parametric"
        ):
            return
        from .recipes import training_preset, preset_batch_size

        name = self.advanced_fields["hypernetwork_recipe"].currentData()
        self.workspace.preferences["advanced_parametric"] = training_preset(name)
        self.workspace.preferences["batch_size"] = preset_batch_size(name)
        self.batch_size.blockSignals(True)
        self.batch_size.setValue(preset_batch_size(name))
        self.batch_size.blockSignals(False)
        self.load_advanced_options("parametric")
        self.save_preferences()

    def reset_advanced_options(self):
        if not self.workspace or self.busy():
            return
        from .workspace import new_project_training_defaults, recommended_epochs

        prefs = self.workspace.preferences
        kind = prefs["capture_type"]
        batch_size, options = new_project_training_defaults(kind)
        prefs["advanced_" + kind] = options
        prefs["static_batch_size" if kind == "static" else "batch_size"] = batch_size
        with QSignalBlocker(self.batch_size):
            self.batch_size.setValue(batch_size)
        if kind == "parametric":
            epochs = recommended_epochs(kind, prefs["input_mode"])
            prefs["epochs"] = prefs["parametric_epochs"] = epochs
            with QSignalBlocker(self.epochs):
                self.epochs.setValue(epochs)
        self.load_advanced_options(kind)
        self.workspace.save()
        self.refresh_training_presets()

    def busy(self):
        return self.worker is not None or getattr(
            self, "play_worker", None
        ) is not None

    def notify_error(self, error):
        QMessageBox.warning(self, "ParaNAM Trainer", str(error))

    def navigate(self, index):
        if index in (1, 2, 3) and not self.workspace:
            self.notify_error("Create or open a project first.")
            return
        if index in (2, 3) and not self.busy():
            try:
                if self.workspace.plan_changed() and not self.apply_plan():
                    return
            except ValueError as error:
                self.notify_error(error)
                return
        if index == 6 and self.pages.currentIndex() != 6:
            self._settings_return_page = self.pages.currentIndex()
        if index == 7 and self.pages.currentIndex() != 7:
            self._editor_return_page = self.pages.currentIndex()
        if index != 6:
            self._stop_settings_audio()
        self.pages.setCurrentIndex(index)
        if index == 1:
            # Settings may have added or rerouted returns while this editor
            # remained selected. Refresh choices outside any popup signal.
            self._refresh_switch_input_map()
        if index == 4 and not self._queue_columns_autosized:
            # Queue is populated even when its polling timer has not fired yet.
            # Fit contents once on first opening; keep columns interactive from
            # then on, so selection and the 600-ms refresh never resize them.
            self._queue_columns_autosized = True
            self.refresh_queue()
            self.queue_table.resizeColumnsToContents()
            padding = self.queue_table.fontMetrics().horizontalAdvance("    ")
            for column in range(self.queue_table.columnCount()):
                self.queue_table.setColumnWidth(
                    column, self.queue_table.columnWidth(column) + padding
                )
        if index == 6:
            self._sync_settings_audio(retry=True)
        self.project_label.setVisible(index not in (6, 7))
        listening = getattr(self, "play_worker", None) is not None
        self.play_transport_bar.setVisible(index != 5 and listening)
        self.footer_note.setVisible(index != 5 and not listening)
        if index == 3:
            self.refresh_rate_preview()
        if index == 5:
            self.refresh_play_models()
        if index == 2:
            self._update_capture_blink()
        self._sync_capture_audio_hold()
        for i, step in enumerate(self.steps):
            step.setChecked(i == index)
        self.back_button.setEnabled(index > 0)
        self.next_button.setVisible(index < 3)
        self.train_button.setVisible(index == 3)
        self.next_button.setText("Train →" if index == 2 else "Next →")
        self.update_enabled()

    def back(self):
        if self.pages.currentIndex() == 6:
            self.navigate(getattr(self, "_settings_return_page", 0))
            return
        if self.pages.currentIndex() == 7:
            self.navigate(getattr(self, "_editor_return_page", 0))
            return
        self.navigate(max(0, self.pages.currentIndex() - 1) if self.workspace else 0)

    def next(self):
        index = self.pages.currentIndex()
        if index == 1 and not self.apply_plan():
            return
        if index == 2 and self.workspace.plan_changed():
            if not self.apply_plan():
                return
        if index == 2 and not self.workspace.training_ready():
            self.notify_error(self.workspace.capture_setup_problem() or "Complete every capture in the plan first.")
            return
        self.navigate(min(3, index + 1))

    def _refresh_recent(self):
        self.recent.clear()
        paths = self.settings.value("recent", [])
        if isinstance(paths, str):
            paths = [paths]
        for value in paths[:RECENT_PROJECT_LIMIT]:
            path = Path(value)
            try:
                metadata = read_json(path / PROJECT_FILENAME, {}, tolerate_corrupt=True)
            except OSError:
                # macOS may deny access to a previously opened location.
                metadata = {}
            if metadata:
                try:
                    self.queue_controller.store.register_legacy(Workspace(path))
                except (OSError, ValueError):
                    pass  # A missing/older project remains visible in Recent projects.
            item = QListWidgetItem(f"{metadata.get('name') or path.name}\n{path}")
            item.setData(Qt.ItemDataRole.UserRole, str(path))
            self.recent.addItem(item)

    def new_project(self):
        if self.busy():
            return
        name, accepted = QInputDialog.getText(self, "New project", "Project name:")
        if not accepted or not name.strip():
            return
        documents = QStandardPaths.writableLocation(
            QStandardPaths.StandardLocation.DocumentsLocation
        )
        parent = self.choose_directory("Choose where to save the project", documents)
        if not parent:
            return
        safe_name = re.sub(r"[^\w .-]", "_", name).strip(" .") or "ParaNAM Project"
        try:
            directory = Path(parent) / safe_name
            workspace = Workspace.create(directory, name.strip(), self.audio_settings())
            self._attach(workspace, use_last_setup=True)
            self.navigate(1)
        except Exception as error:
            self.notify_error(error)

    def import_dataset(self):
        if self.busy():
            return
        path, _ = self.choose_open_file("Import capture dataset", "Capture dataset JSON (*.json)")
        if not path:
            return
        try:
            from .dataset_exchange import import_dataset, read_manifest

            manifest = read_manifest(path)
            parent = self.choose_directory("Choose where to save the imported project", str(Path(path).parent))
            if not parent:
                return
            safe_name = re.sub(r"[^\w .-]", "_", manifest.name).strip(" .")[:80] or "Imported dataset"
            with foreground_operation(self, immediate=True):
                workspace = run_calculation(self, lambda: import_dataset(path, Path(parent) / safe_name))
                self._attach(workspace, use_last_setup=True)
                self.navigate(3)
        except Exception as error:
            self.notify_error(error)

    def open_project_dialog(self):
        path = self.choose_directory("Open ParaNAM or NAM capture project")
        if path:
            self.open_project(Path(path))

    def open_project(self, directory):
        if self.busy():
            return
        try:
            with foreground_operation(self, immediate=True):
                workspace = run_calculation(self, lambda: Workspace(directory))
                self._attach(workspace, use_last_setup=True)
                self.navigate(1)
                self.refresh_training()
        except Exception as error:
            self.notify_error(error)

    def _attach(self, workspace, use_last_setup=False, *, register_recent=True):
        self.session = None
        self._audio_hold_key = None
        self._play_model_options_loaded = False
        self.scene.stop_blink()
        self._last_recorded_params = None
        self._confirmed_capture = None
        self.rig_ready.setChecked(False)
        self.initialize_global_setup(workspace)
        self.workspace = workspace
        from .recovery import RecoveryRequired

        try:
            self.queue_controller.store.register_legacy(workspace)
        except RecoveryRequired:
            pass  # Opening a project must remain available for queue rebuilding.
        self.project_label.setText(
            '<span style="color: #ffffff; font-size: 19px; font-weight: 700;">'
            f'{escape(workspace.project.name or workspace.directory.name)}'
            '</span>  ·  Automatically saved'
        )
        if register_recent:
            paths = self.settings.value("recent", [])
            if isinstance(paths, str):
                paths = [paths]
            current = str(workspace.directory)
            recent = [current, *(path for path in paths if path != current)]
            self.settings.setValue("recent", recent[:RECENT_PROJECT_LIMIT])
            self._refresh_recent()
        self._loading = True
        try:
            prefs = workspace.preferences
            self.capture_kind.setCurrentIndex(
                max(0, self.capture_kind.findData(prefs["capture_type"]))
            )
            metadata = dict(workspace.project.user_metadata)
            if not metadata.get("modeled_by"):
                author = self.settings.value("last_model_author", "", type=str)
                if author:
                    metadata["modeled_by"] = author
                    workspace.project.user_metadata = metadata
            # Existing projects use their historical dataset calibration, not
            # the currently connected interface. Settings are defaults only
            # for projects without a capture history/calibration.
            calibration = workspace.capture_calibration()
            historical = bool(workspace.project.captured_entries()
                              or prefs.get("capture_calibration")
                              or any(calibration.get(key) is not None for key in
                                     ("input_level_dbu", "output_level_dbu")))
            for key, check, spin in (
                ("input_level_dbu", self.input_calibration, self.input_dbu),
                ("output_level_dbu", self.output_calibration, self.output_dbu),
            ):
                if key in metadata:
                    continue
                value = calibration.get(key)
                if value is not None:
                    metadata[key] = value
                elif not historical and check.isChecked():
                    metadata[key] = spin.value()
            workspace.project.user_metadata = dict(metadata)
            self.metadata_editor.set_metadata(metadata)
            # A prior project's constrained spinbox range must not clip saved
            # capture counts when opening another project.
            self.n_train.setRange(1, 1000000)
            self.n_validation.setRange(0, 1000000)
            for field, key in (
                (self.n_train, "n_train"),
                (self.n_validation, "n_validation"),
                (self.seed, "seed"),
                (self.rounds, "rounds"),
                (self.additions, "additions"),
                (self.epochs, "epochs"),
            ):
                field.setValue(prefs[key])
            self.batch_size.setValue(workspace.training_batch_size())
            self.load_advanced_options()
            self.corners.setChecked(prefs["corners"])
            self.include_default_as_additional_capture.setChecked(
                prefs["include_default_as_additional_capture"]
            )
            self.lhs_method.setCurrentIndex(
                max(0, self.lhs_method.findData(prefs.get("lhs_method", "sobol")))
            )
            self.validation_method.setCurrentIndex(
                max(0, self.validation_method.findData(
                    prefs.get("validation_method", "independent")
                ))
            )
            # Hidden training method is pinned to Normal for all parametric captures.
            self.mode.setCurrentIndex(self.mode.findData("normal"))
            self.signal_mode.setCurrentIndex(
                max(0, self.signal_mode.findData(prefs["input_mode"]))
            )
            self.custom_label.setText(
                "Bundled Faverooo stimulus" if prefs["input_mode"] == "faverooo" else prefs.get("custom_input") or "No custom file selected"
            )
            self.signal_strategy.setCurrentIndex(
                max(0, self.signal_strategy.findData(prefs.get("signal_strategy", "full")))
            )
            self.anchor_seconds.setRange(1, 1e9)
            self.anchor_seconds.setValue(prefs.get("anchor_seconds", 10))
            self.chunk_seconds.setRange(1, 1e9)
            self.chunk_seconds.setValue(prefs.get("chunk_seconds", 10))
            self.cloud_training_engine.setCurrentIndex(0)
            self._refresh_local_training_devices()
            # Legacy devices map onto GPU/CPU/Kaggle/Colab explicitly; the
            # note is shown, and save_preferences() persists the new value.
            from .fast_cpu_options import migrate_preferences
            migration = dict(prefs)
            if workspace.training_options().get("fast_cpu_vulkan"):
                migration["advanced_training"] = {"fast_cpu_vulkan": True}
            notes = migrate_preferences(migration, resolve_auto=False)
            device = migration["device"]
            if notes:
                self._device_migration_notes = notes
                if hasattr(self, "training_status"):
                    self.training_status.setText("Device migration: " + "; ".join(notes))
            # Retain the mapped choice even on a different computer; the
            # worker reports an unavailable backend rather than silently
            # running on another resource.
            self.accelerator.setCurrentIndex(max(0, self.accelerator.findData(device)))
        finally:
            self._loading = False
        self.save_preferences()
        self.remember_setup()
        self.refresh_controls()
        self.refresh_captures()
        self._diagram()
        self.refresh_training()
        self.update_enabled()

    def open_asio_settings(self):
        from .audio_devices import show_asio_control_panel

        device = self.device.currentData()
        if self.busy() or self.play_worker is not None or not device or device.host_api != "ASIO":
            return
        try:
            self.close_audio()
            show_asio_control_panel(device, int(self.winId()))
            self.refresh_devices()
        except Exception as error:
            self.notify_error(error)

    def refresh_devices(self):
        if self.busy():
            return
        self._audio_devices_dirty = False
        self._settings_audio_error_key = None
        self.close_audio()
        selected = self.device.currentData()
        raw = self.device.raw_device()
        setup = self.last_setup() or {}
        wanted = setup.get("audio", {})
        disabled = setup.get("audio_disabled", False)
        identity = (
            (raw.host_api, raw.name)
            if raw
            else (wanted.get("host_api"), wanted.get("input_device"))
        )
        wanted_output = device_names(selected)[1] if selected else wanted.get("output_device")
        self._loading = True
        try:
            self.device.clear()
            self.device.addItem("None", None)
            self.device.setItemData(0, True, Qt.ItemDataRole.UserRole + 1)
            self._all_audio_devices = list(list_devices(refresh=True))
            self._devices = [
                d for d in self._all_audio_devices
                if d.max_input_channels > 0
                and (d.max_output_channels > 0 or d.host_api == "Core Audio")
            ]
            for info in self._devices:
                self.device.addItem(f"{info.name}  ·  {info.host_api}", info)
            if disabled:
                self.device.setCurrentIndex(0)
            elif identity[1]:
                index = next(
                    (
                        i
                        for i, info in enumerate(self._devices, start=1)
                        if (info.host_api, info.name) == identity
                    ),
                    None,
                )
                if index is None:
                    self.device.addItem(f"Unavailable: {identity[1]}", None)
                    index = self.device.count() - 1
                self.device.setCurrentIndex(index)
            elif self._devices:
                self.device.setCurrentIndex(1)
            self._refresh_output_devices(wanted_output)
        except Exception as error:
            self.route_status.setText(str(error))
        finally:
            self._loading = False
        self._device_changed()

    def _refresh_output_devices(self, wanted=None):
        raw = self.device.raw_device()
        core = raw is not None and raw.host_api == "Core Audio"
        self._interface_label.setText("Input device" if core else "Interface")
        self._interface_form.setRowVisible(self.output_device, core)
        with QSignalBlocker(self.output_device):
            self.output_device.clear()
            self.output_device.addItem("None", None)
            if core:
                outputs = [
                    d for d in self._all_audio_devices
                    if d.host_api == "Core Audio" and d.max_output_channels > 0
                ]
                for d in outputs:
                    self.output_device.addItem(d.name, d)
                match = next(
                    (i for i, d in enumerate(outputs, 1)
                     if (d.name == wanted if wanted is not None else d.index == raw.index)),
                    0,
                )
                if wanted is not None and not match:
                    self.output_device.addItem(f"Unavailable: {wanted}", None)
                    match = self.output_device.count() - 1
                self.output_device.setCurrentIndex(match)
        self._schedule_settings_alignment()

    def _reconnect_device(self):
        from PySide6.QtWidgets import QApplication

        if (
            self.busy()
            or getattr(self, "_foreground_calculation", False)
            or QApplication.activeModalWidget()
        ):
            return
        # Refresh only after a hardware notification or an explicit click.
        # Reinitializing PortAudio on a timer repeatedly unloads ASIO drivers.
        if not self._audio_devices_dirty:
            if (sys.platform == "win32" or self.device.currentData() is not None
                    or self.audio_interface_disabled()):
                return
        try:
            self.refresh_devices()
        except Exception:
            pass  # A temporary driver error must not replace the saved interface.

    def _check_system_mono(self):
        from nam.capture.mono_audio import mono_message, mono_blocks

        if not self.isVisible() or self.busy() or QApplication.activeModalWidget():
            return
        device = self.device.currentData()
        if device is None:
            return
        message = mono_message(device.host_api)
        if message != getattr(self, "_mono_warning", None):
            self._mono_warning = message
            if message:
                if mono_blocks(device.host_api):
                    worker = self.settings_audio_worker
                    if worker is not None and worker.test_signal[0]:
                        worker.set_test_signal(False, 0.0)
                        self.route_button.setText("Test connection")
                self.notify_error(message)

    def _device_changed(self, *selection):
        if self._loading:
            return
        if selection:
            self._audio_disabled = bool(self.device.currentData(Qt.ItemDataRole.UserRole + 1))
            self._refresh_output_devices()
        self.close_audio()
        info = self.device.currentData()
        self._play_model_options_loaded = False
        self._populate_audio_controls(info)
        self._refresh_return_rows()
        self._refresh_send_rows()
        self.restore_interface_calibration(info)
        self.save_audio()
        self.asio_settings_button.setVisible(info is not None and info.host_api == "ASIO")
        QTimer.singleShot(0, self._check_system_mono)

    def audio_interface_disabled(self):
        return self._audio_disabled

    def _populate_audio_controls(self, info):
        if info:
            result = capabilities(info)
            same_device = getattr(self, "_audio_device_key", None) == (
                info.host_api,
                info.name,
            )
            self._audio_device_key = (info.host_api, info.name)
            remembered = self.remembered_audio_route(info)
            if not same_device:
                self.capture_level.set_level_limit(0.0)
                self._capture_inputs = remembered.get("capture_inputs", [])
                self._send_outputs = remembered.get("send_outputs", [])
            previous_buffer = remembered.get(
                "blocksize", self.buffer.currentData() if same_device else None
            )
            for key, combo, names, default in (
                ("input_channel", self.input_channel, result.inputs, 1),
                ("loopback_input_channel", self.loop_input, result.inputs, 2),
                ("output_channel", self.output_channel, result.outputs, 1),
                ("loopback_output_channel", self.loop_output, result.outputs, 2),
                (
                    "instrument_input_channel",
                    self.instrument_input,
                    result.inputs,
                    None,
                ),
                ("monitor_output_left", self.monitor_left, result.outputs, None),
                ("monitor_output_right", self.monitor_right, result.outputs, None),
            ):
                previous = remembered.get(
                    key, combo.currentData() if same_device else default
                )
                combo.blockSignals(True)
                combo.clear()
                combo.addItem("None", None)
                for number, name in enumerate(names, 1):
                    combo.addItem(name, number)
                combo.setCurrentIndex(max(0, combo.findData(previous)))
                combo.blockSignals(False)
            self.buffer.blockSignals(True)
            self.buffer.clear()
            for size in result.buffers:
                self.buffer.addItem(f"{size} samples", size)
            if not result.buffers:
                self.buffer.addItem("Driver managed (size not exposed)", 0)
            wanted = (
                previous_buffer
                if previous_buffer in result.buffers
                else result.default_buffer
            )
            self.buffer.setCurrentIndex(max(0, self.buffer.findData(wanted)))
            self.buffer.setToolTip(result.note)
            self.buffer.blockSignals(False)
            if "loopback_enabled" in remembered:
                self.loop_enabled.blockSignals(True)
                self.loop_enabled.setChecked(remembered["loopback_enabled"])
                self.loop_enabled.blockSignals(False)
            if "playback_blocksize" in remembered:
                self._playback_blocksize = remembered["playback_blocksize"]
            if min(info.max_input_channels, info.max_output_channels) < 2:
                self.loop_enabled.setToolTip(
                    "Clean loopback needs a second input and output. Choose a driver with both channels or disable loopback."
                )
            else:
                self.loop_enabled.setToolTip(
                    "Use a separate clean timing reference on the selected channels."
                )

    def audio_settings(self):
        info = self.device.currentData()
        input_name, output_name = device_names(info) if info else (None, None)
        return AudioSettingsModel(
            host_api=info.host_api if info else None,
            input_device=input_name,
            output_device=output_name,
            input_channel=self.input_channel.currentData(),
            capture_inputs=self._capture_inputs,
            send_outputs=self._effective_send_outputs(),
            instrument_input_channel=self.instrument_input.currentData(),
            monitor_output_left=self.monitor_left.currentData(),
            monitor_output_right=self.monitor_right.currentData(),
            monitor_return_enabled=self.monitor_return.isChecked(),
            verify_asio_timing=self.verify_asio_timing.isChecked(),
            output_channel=self.output_channel.currentData(),
            loopback_input_channel=(
                self.loop_input.currentData() if self.loop_enabled.isChecked() else None
            ),
            loopback_output_channel=(
                self.loop_output.currentData()
                if self.loop_enabled.isChecked()
                else None
            ),
            blocksize=self.buffer.currentData() or 0,
        )

    def _diagram(self):
        required = bool(
            self.workspace and self.capture_kind.currentData() == "parametric"
        )
        if required:
            self.loop_enabled.blockSignals(True)
            self.loop_enabled.setChecked(True)
            self.loop_enabled.blockSignals(False)
        self.loop_enabled.setEnabled(not required)
        self.loop_enabled.setToolTip(
            "A separate clean loopback is required for parametric captures."
            if required
            else "Use a separate clean timing reference."
        )
        self.loop_input.setEnabled(self.loop_enabled.isChecked())
        self.loop_output.setEnabled(self.loop_enabled.isChecked())

    def _save_capture_audio_option(self, name, checked):
        if self._loading:
            return
        if name == "verify_asio_timing" and self.worker is not None:
            audio = AudioSettingsModel.model_validate((self.last_setup() or {}).get("audio", {}))
            with QSignalBlocker(self.verify_asio_timing):
                self.verify_asio_timing.setChecked(audio.verify_asio_timing)
            return
        if self.session is not None:
            setattr(self.session.project.audio, name, checked)
        self.remember_setup()

    def save_audio(self, *_):
        if self._loading or self.busy():
            return
        self._update_send_level_limit()
        self._diagram()
        self._update_return_channel_choices()
        self._update_send_channel_choices()
        self._refresh_input_meters()
        self.remember_setup()
        self._refresh_play_calibration()
        self._sync_capture_audio_hold()
        self._sync_settings_audio()

    def save_calibration(self, *_):
        if self._loading or self.busy():
            return
        self.remember_setup()
        self._refresh_play_calibration()

    def save_instrument_calibration(self, *_):
        self.save_calibration()

    def save_send_calibration(self, *_):
        if self._loading or self.busy():
            return
        try:
            level = self.capture_level.level()
            if level is not None:
                self._send_dbu_reference = (level, self.input_dbu.value())
            self._update_send_level_limit()
            self.save_calibration()
            self._sync_settings_audio()
        except ValueError as error:
            self.notify_error(error)

    def apply_instrument_calibration(self, value):
        self._apply_level_calibration(
            self.instrument_calibration, self.instrument_dbu, value
        )

    def save_capture_level(self, *_):
        if self._loading or self.busy():
            return
        try:
            level = self.capture_level.level()
            if level is not None and self.input_calibration.isChecked():
                reference = self._send_dbu_reference
                if reference is None:
                    previous = (self.last_setup() or {}).get("capture_level_dbfs", level)
                    if previous is not None:
                        reference = self._send_dbu_reference = (previous, self.input_dbu.value())
                if reference is not None:
                    measured_level, dbu = reference
                    with QSignalBlocker(self.input_dbu):
                        self.input_dbu.setValue(dbu + (level - measured_level))
            self._scale_send_references(level)
            self._refresh_send_calibration_labels()
            self.remember_setup()
            self._refresh_play_calibration()
            worker = getattr(self, "settings_audio_worker", None)
            if worker is not None:
                worker.audio = self.audio_settings()
                worker.set_test_signal(worker.test_signal[0], level)
        except (ValueError, AudioDeviceError) as error:
            self._stop_settings_audio()
            self.notify_error(error)

    def _set_capture_level(self, level):
        self.capture_level.set_level(level)
        self.save_capture_level()

    def _apply_level_calibration(self, check, field, value):
        self._loading = True
        try:
            field.setValue(value)
            check.setChecked(True)
        finally:
            self._loading = False
        if check is self.input_calibration:
            self.save_send_calibration()
        else:
            self.save_calibration()

    def _apply_send_calibration(self, dbu, volts):
        self._send_voltage_reference = (self.capture_level.level(), volts)
        self._apply_level_calibration(self.input_calibration, self.input_dbu, dbu)

    def calibrate_levels(self):
        if not self.device.currentData():
            self.notify_error("Select your audio interface before calibrating.")
            return
        try:
            if (
                self.input_channel.currentData() is None
                or self.output_channel.currentData() is None
            ):
                raise ValueError(
                    "Select a Send output and Return input before calibrating."
                )
            from nam.capture.mono_audio import MonoGuard
            MonoGuard(self.device.currentData().host_api).require()
            # Calibration owns the existing duplex stream until the modal
            # closes. Suspend Settings noise, not the actual audio device.
            self._stop_settings_audio()
            self._sync_capture_audio_hold()
            self._calibrating = True
            selected_return = self.input_channel.currentData()
            dialog = LevelCalibrationDialog(
                self.device.currentData(),
                selected_return,
                self.output_channel.currentData(),
                self.buffer.currentData() or 0,
                self.capture_level.level(),
                getattr(self, "_calibration_frequency", 1000.0),
                self,
                channel_names=(
                    self.input_channel.itemText(self.input_channel.findData(selected_return)),
                    self.output_channel.currentText(),
                ),
                instrument_channel=self.instrument_input.currentData(),
                instrument_name=self.instrument_input.currentText(),
                additional_outputs=[dict(s) for s in self._send_outputs],
                output_level_max=self.capture_level.maximum(),
                additional_inputs=[dict(s) for s in self._capture_inputs if s.get("channel") is not None],
                send_voltage_reference=self._send_voltage_reference,
                recorder=self._capture_recorder,
                rate=(self.workspace.project.sample_rate if self.workspace else None) or 48000,
            )
            dialog.level_changed.connect(self._set_capture_level)
            self._level_calibration_dialog = dialog
            dialog.send_output_calibrated.connect(
                lambda channel, value: self._apply_selected_send_calibration(channel, value, dialog.volts.value())
            )
            dialog.measurement_calibrated.connect(self._apply_measurement_calibration)
            dialog.exec()
            self._calibration_frequency = dialog.frequency.value()
            self.remember_setup()
        except ValueError as error:
            self.notify_error(error)
        finally:
            self._level_calibration_dialog = None
            self._calibrating = False
            self._sync_capture_audio_hold()
            self._sync_settings_audio()

    def _refresh_chunk_duration_limit(self):
        prefs = self.workspace.preferences
        if prefs["capture_type"] != "parametric" or prefs["signal_strategy"] != "chunks":
            return
        from .chunk_signals import anchor_duration_limit, duration_limit
        try:
            anchor_limit = anchor_duration_limit(self.workspace.directory, prefs)
            maximum_anchor = math.floor(anchor_limit * 1e6 + 1e-8) / 1e6
            with QSignalBlocker(self.anchor_seconds):
                self.anchor_seconds.setEnabled(True)
                self.anchor_seconds.setRange(1, maximum_anchor)
                self.anchor_seconds.setValue(min(prefs.get("anchor_seconds", 10), maximum_anchor))
            prefs["anchor_seconds"] = self.anchor_seconds.value()
            limit = duration_limit(self.workspace.directory, prefs)
        except (ValueError, OSError, RuntimeError):
            self.anchor_seconds.setEnabled(False)
            self.chunk_seconds.setEnabled(False)
            return
        maximum = math.floor(limit * 1e6 + 1e-8) / 1e6
        if maximum < 1:
            self.chunk_seconds.setEnabled(False)
            return
        with QSignalBlocker(self.chunk_seconds):
            self.chunk_seconds.setEnabled(True)
            self.chunk_seconds.setRange(1, maximum)
            self.chunk_seconds.setValue(min(prefs.get("chunk_seconds", 10), maximum))
        prefs["chunk_seconds"] = self.chunk_seconds.value()

    def import_inputs(self):
        if not self.workspace or self.busy():
            return
        path, _ = self.choose_open_file(
            "Choose custom training WAV (mono, 48 kHz)", "WAV audio (*.wav)"
        )
        if not path:
            return
        try:
            import uuid
            import soundfile as sf

            info = sf.info(path)
            if info.channels != 1 or info.samplerate != 48000:
                raise ValueError(
                    "Custom training input must be mono at 48 kHz, matching the fixed validation file."
                )
            if info.frames < 48000:
                raise ValueError(
                    "The custom training signal must be at least one second long."
                )
            folder = self.workspace.directory / "signals"
            folder.mkdir(exist_ok=True)
            relative = "signals/custom-" + uuid.uuid4().hex[:8] + ".wav"
            shutil.copy2(path, self.workspace.directory / relative)
            self.workspace.preferences["custom_input"] = relative
            self.custom_label.setText(Path(path).name)
            self.workspace.save()
            self.save_preferences()
        except Exception as error:
            self.notify_error(error)

    def close_audio(self):
        self._stop_settings_audio()
        self._capture_recorder.close()
        self.session = None
        self._audio_hold_key = None

    def showEvent(self, event):
        QApplication.instance().installEventFilter(self._value_wheel_guard)
        for panel in (self.audio_card, self.calibration_card):
            panel.installEventFilter(self._settings_geometry)
        self._schedule_settings_alignment()
        super().showEvent(event)
        QTimer.singleShot(0, self._sync_capture_audio_hold)

    def _sync_capture_audio_hold(self):
        """Keep the selected duplex stream available across pages and projects."""
        if (
            self.worker is not None
            or self.busy()
            or not self.isVisible()
            or self._close_after_pause
            or getattr(self, "_restoring_setup", False)
            or getattr(self, "_calibrating", False)
            or getattr(self, "_closing_settings_audio", False)
            or getattr(self, "play_worker", None) is not None
        ):
            return
        device = self.device.currentData()
        if device is None:
            return
        audio = self.audio_settings()
        rate = (self.workspace.project.sample_rate if self.workspace else None) or 48000
        indices = device_indices(device)
        key = (indices, audio.model_dump_json(), rate)
        if self._audio_hold_key == key:
            return
        session = self._get_session()
        self._audio_hold_key = key
        try:
            session.reserve_audio(
                lambda error: self.capture_stream_failed.emit(session, error),
                **(
                    {"device_index": indices[0]} if indices[0] == indices[1]
                    else {"device_indices": indices}
                ),
            )
        except Exception as error:
            self._capture_audio_hold_failed(session, error)

    def _capture_audio_hold_failed(self, session, error):
        if self.session is session and self.worker is None:
            status = self.route_status if self.pages.currentIndex() == 6 else self.capture_status
            status.setText(f"Audio interface unavailable: {error}")

    def _get_session(self):
        if self.session is None:
            if self.workspace:
                self.session = CaptureSession(
                    self.workspace.project.model_copy(
                        update={"audio": self.audio_settings()}
                    ),
                    self.workspace.directory,
                    recorder=self._capture_recorder,
                )
            else:
                project = CaptureProject(
                    knobs=[], audio=self.audio_settings(), sample_rate=48000
                )
                cache = Path(
                    QStandardPaths.writableLocation(
                        QStandardPaths.StandardLocation.CacheLocation
                    )
                )
                self.session = CaptureSession(project, cache, recorder=self._capture_recorder)
        elif self.workspace and self.session.project is not self.workspace.project:
            # An idle reservation may predate edits made before Record was pressed.
            self.session.project = self.workspace.project.model_copy(
                update={"audio": self.audio_settings()}
            )
        elif self.workspace is None:
            self.session.project.audio = self.audio_settings()
        if self.workspace:
            self.session.project.audio = self.audio_settings()
        return self.session

    def run_audio(self, operation, success):
        if self.busy():
            return
        self.cancel_token = CancelToken()
        self.worker = SessionWorker(operation, self.cancel_token, self)
        self.worker.progress.connect(
            lambda value: self.capture_progress.setValue(int(value * 100))
        )
        self.worker.succeeded.connect(success)
        self.worker.failed.connect(self.notify_error)
        self.worker.cancelled.connect(
            lambda: self.capture_status.setText(
                "Capture cancelled; saved captures are unchanged."
            )
        )
        self.worker.finished.connect(self._audio_finished)
        self.verify_asio_timing.setEnabled(False)
        self.capture_passes.setEnabled(False)
        self.worker.start()
        self.update_enabled()

    def _audio_finished(self):
        if self.workspace and self.session:
            self.workspace.project = self.session.project
        self.worker.deleteLater()
        self.worker = None
        self.cancel_token = None
        self.verify_asio_timing.setEnabled(True)
        self.capture_passes.setEnabled(True)
        if self._pending_capture_metadata is not None:
            metadata = self._pending_capture_metadata
            self._pending_capture_metadata = None
            self.save_metadata(metadata)
        self.refresh_captures()
        self.update_enabled()
        report = getattr(self, "_capture_recheck_report", None)
        if report is not None:
            self._capture_recheck_report = None
            summary = (f"Re-checked {report['checked']} capture(s); "
                       f"{report['warnings']} with findings, {report['limited']} with unavailable checks. "
                       f"{report['synthetic']} synthetic Mute capture(s) skipped.")
            self.capture_status.setText(summary)
            self.capture_status.setToolTip("\n".join(report["details"]))
        self._audio_hold_key = None
        self._sync_capture_audio_hold()
        if self._close_after_pause:
            self.close()

    def _refresh_input_meters(self):
        primary = self.input_channel.currentData()
        loopback = self.loop_input.currentData() if self.loop_enabled.isChecked() else None
        inputs = tuple((s["channel"], s["name"]) for s in self._capture_inputs
                       if s.get("channel") is not None and s["channel"] not in (primary, loopback)) if self.device.currentData() else ()
        outputs = tuple((s["channel"], s["name"]) for s in self._send_outputs
                        if s.get("channel") is not None) if self.device.currentData() else ()
        key = (inputs, outputs)
        if key == self._extra_input_meter_key:
            return
        self._extra_input_meter_key = key
        for widget in self._extra_input_meter_widgets:
            self._route_meter_grid.removeWidget(widget)
            widget.hide()
            widget.deleteLater()
        self._extra_input_meter_widgets = []
        self._extra_input_meters, self._extra_output_meters = {}, {}
        row = 0

        def primary_row(name):
            nonlocal row
            widgets = (getattr(self, f"route_{name}_title"), getattr(self, f"route_{name}_meter"), getattr(self, f"route_{name}_peak"))
            for widget in widgets:
                self._route_meter_grid.removeWidget(widget)
            for column, widget in enumerate(widgets):
                self._route_meter_grid.addWidget(widget, row, column)
            row += 1

        def extra_rows(channels, destination):
            nonlocal row
            for channel, name in channels:
                widgets = (label(name), HorizontalLevelMeter(), label("−∞ dBFS"))
                widgets[2].setAlignment(Qt.AlignmentFlag.AlignRight)
                widgets[2].setMinimumWidth(82)
                for column, widget in enumerate(widgets):
                    self._route_meter_grid.addWidget(widget, row, column)
                    self._extra_input_meter_widgets.append(widget)
                destination[channel] = widgets[1:]
                row += 1

        primary_row("send")
        extra_rows(outputs, self._extra_output_meters)
        primary_row("return")
        extra_rows(inputs, self._extra_input_meters)
        primary_row("loopback_send")
        primary_row("loopback_return")

    def _output_route_metered(self, values):
        for channel, (meter, peak) in getattr(self, "_extra_output_meters", {}).items():
            value = float(values.get(channel, 0.0))
            self._display_route_level(meter, peak, value)

    def _input_route_metered(self, values):
        for channel, (meter, peak) in self._extra_input_meters.items():
            value = float(values.get(channel, 0.0))
            self._display_route_level(meter, peak, value)

    def _display_route_level(self, meter, peak, value):
        if value <= 1e-6 and getattr(self, "settings_audio_worker", None) is None:
            meter.clear_levels()
        else:
            meter.set_levels([value])
        peak.setText(meter.peak_text())

    def _route_metered(self, send, returned, loopback_send=0.0, loopback_return=0.0):
        for name, value in (
            ("send", send),
            ("return", returned),
            ("loopback_send", loopback_send),
            ("loopback_return", loopback_return),
        ):
            self._display_route_level(getattr(self, f"route_{name}_meter"), getattr(self, f"route_{name}_peak"), value)

    def _update_plan_rule_buttons(self, *_):
        selected = self.plan_rule_list.currentRow() >= 0
        self.edit_rule_button.setEnabled(selected and self.add_rule_button.isEnabled())
        self.delete_rule_button.setEnabled(selected)

    def _refresh_plan_rules(self):
        row = self.plan_rule_list.currentRow()
        self.plan_rule_list.clear()
        rules = self.workspace.plan_rules()
        self.plan_rule_list.addItems([describe_rule(rule) for rule in rules])
        self.add_rule_button.setEnabled(bool(self.workspace.draft_controls))
        self.plan_rule_list.setCurrentRow(min(max(0, row), len(rules) - 1))
        self.plan_rule_list.setVisible(bool(rules))
        self._update_plan_rule_buttons()

    def edit_plan_rule(self, *, add=False):
        if not self.workspace or self.busy():
            return
        rules = self.workspace.plan_rules()
        index = -1 if add else self.plan_rule_list.currentRow()
        if not add and index < 0:
            return
        controls = [control_from_dict(c) for c in self.workspace.draft_controls]
        dialog = PlanRuleDialog(self, controls, rules[index] if index >= 0 else None)
        if not dialog.exec():
            return
        if index >= 0:
            rules[index] = dialog.rule
        else:
            rules.append(dialog.rule)
        self._save_plan_rules(rules)

    def delete_plan_rule(self):
        index = self.plan_rule_list.currentRow()
        if self.workspace and index >= 0 and not self.busy():
            rules = self.workspace.plan_rules()
            rules.pop(index)
            self._save_plan_rules(rules)

    def _save_plan_rules(self, rules):
        self.workspace.preferences["draft_plan_rules"] = [r.model_dump(mode="json") for r in rules]
        self._refresh_plan_rules()
        self.refresh_recommendation()
        self.save_preferences()

    def refresh_controls(self, *, refresh_recommendation=True):
        if not self.workspace:
            return
        controls = [control_from_dict(data) for data in self.workspace.draft_controls]
        current = getattr(self, "selected_control_index", -1)
        if not 0 <= current < len(controls):
            current = 0 if controls else -1
        self.selected_control_index = current
        self.control_strip.set_controls(controls, current)
        self._refresh_plan_rules()
        self.control_editor.setVisible(current >= 0)
        self.control_error.hide()
        if current >= 0:
            self._load_control_editor(controls[current])
        if refresh_recommendation:
            self.refresh_recommendation()

    def add_control(self):
        if not self.workspace or self.busy():
            return
        names = {data["name"].casefold() for data in self.workspace.draft_controls}
        number = len(self.workspace.draft_controls) + 1
        while f"control {number}" in names:
            number += 1
        self.workspace.draft_controls.append(
            KnobSpec(f"Control {number}", 0, 10, 0.5, 5).to_dict()
        )
        self.selected_control_index = len(self.workspace.draft_controls) - 1
        self.workspace.save()
        self.refresh_controls(refresh_recommendation=False)
        self.refresh_recommendation(True)

    def select_control(self, index):
        if self.workspace and 0 <= index < len(self.workspace.draft_controls):
            if index == getattr(self, "selected_control_index", -1):
                return
            self.selected_control_index = index
            # Selecting a card only changes the editor and its visual state;
            # capture recommendations depend on the controls, not selection.
            self.refresh_controls(refresh_recommendation=False)

    def reorder_controls(self, source, target):
        if not self.workspace or self.busy() or source == target:
            return
        self.workspace.move_control(source, target)
        self.selected_control_index = target
        self.refresh_controls()

    def _load_control_editor(self, control):
        from PySide6.QtCore import QSignalBlocker

        widgets = (
            self.control_kind,
            self.control_gain,
            self.control_clean_volume,
            self.control_mute_min,
            self.control_mute_max,
            self.switch_positions,
            self.control_name,
            self.control_min,
            self.control_max,
            self.control_step,
            self.control_default,
            self.control_bias,
            self.switch_mode,
            self.switch_default,
        )
        blockers = [QSignalBlocker(widget) for widget in widgets]
        try:
            self.control_name.setText(control.name)
            is_switch = isinstance(control, SwitchSpec)
            self.control_kind.setCurrentIndex(int(is_switch))
            self.control_pages.setCurrentIndex(int(is_switch))
            switch = control if is_switch else SwitchSpec(control.name, ("Position 1", "Position 2"), planning_mode="simple")
            self.switch_mode.setCurrentIndex(self.switch_mode.findData("inputs" if switch.input_channels else switch.planning_mode))
            self.switch_positions.clear()
            positions = switch.option_indices or range(len(switch.enum_names))
            for neural_index in sorted(range(len(positions)), key=positions.__getitem__):
                self._insert_switch_position(switch.enum_names[neural_index], neural_index)
                self.switch_positions.item(self.switch_positions.count() - 1).setData(
                    Qt.ItemDataRole.UserRole + 1,
                    switch.input_channels[neural_index] if switch.input_channels else None,
                )
            self.switch_positions.setCurrentRow(0)
            other = next((c["name"] for i, c in enumerate(self.workspace.draft_controls)
                          if i != self.selected_control_index and c.get("input_channels")), None)
            inputs_index = self.switch_mode.findData("inputs")
            self.switch_mode.model().item(inputs_index).setEnabled(other is None)
            self.switch_mode.setItemText(inputs_index, "Complex switch from different audio inputs" + (" (already in use)" if other else ""))
            self.switch_mode.setItemData(inputs_index, f"Already assigned to {other}" if other else "Record each position from a different return in one take.", Qt.ItemDataRole.ToolTipRole)
            self._refresh_switch_input_map()
            self._refresh_switch_defaults(switch.default)
            self._update_switch_position_buttons()

            knob = control if not is_switch else KnobSpec(control.name, 0, 10, 0.5, 5)
            for widget, value in (
                (self.control_min, knob.min),
                (self.control_max, knob.max),
                (self.control_step, knob.step),
                (self.control_default, knob.default),
            ):
                widget.setValue(value)
            self.control_bias.setCurrentIndex(self.control_bias.findData(knob.sampling_bias))
            self.control_gain.setChecked(knob.is_gain)
            self.control_clean_volume.setChecked(knob.clean_volume)
            self.control_mute_min.setChecked(knob.mute_at_min)
            self.control_mute_max.setChecked(knob.mute_at_max)
            self.control_clean_volume.setEnabled(not knob.is_gain)
            self._control_volume_changed(knob.clean_volume, reset=False)
        finally:
            for blocker in blockers:
                blocker.unblock()

    def _control_volume_changed(self, checked, reset=True):
        if checked and reset:
            self.control_step.setValue(min(1.0, self.control_max.value() - self.control_min.value()))
        for field in (self.control_gain, self.control_mute_min, self.control_mute_max):
            if checked and reset:
                field.setChecked(False)
            field.setEnabled(not checked)
        self.control_bias.setEnabled(not checked)

    def _switch_items(self):
        return [self.switch_positions.item(row) for row in range(self.switch_positions.count())]

    def _insert_switch_position(self, name, neural_index):
        item = QListWidgetItem(name)
        item.setFlags((item.flags() | Qt.ItemFlag.ItemIsEditable) & ~Qt.ItemFlag.ItemIsDropEnabled)
        item.setData(Qt.ItemDataRole.UserRole, neural_index)
        self.switch_positions.addItem(item)

    def _refresh_switch_defaults(self, default=None):
        from PySide6.QtCore import QSignalBlocker

        blocker = QSignalBlocker(self.switch_default)
        if default is None:
            default = self.switch_default.currentData()
        self.switch_default.clear()
        for item in self._switch_items():
            self.switch_default.addItem(item.text(), item.data(Qt.ItemDataRole.UserRole))
        self.switch_default.setCurrentIndex(max(0, self.switch_default.findData(default)))
        blocker.unblock()

    def _switch_positions_changed(self, *_):
        if self.switch_positions.state() == QAbstractItemView.State.EditingState:
            self._switch_edit_timer.start()
            return
        self._finish_switch_positions_changed()

    def _finish_switch_positions_changed(self):
        self._refresh_switch_defaults()
        self.save_control()
        self._refresh_switch_input_map()

    def _update_switch_position_buttons(self, *_):
        row = self.switch_positions.currentRow()
        count = self.switch_positions.count()
        self.switch_add_button.setEnabled(count < 1024)
        self.switch_delete_button.setEnabled(count > 2 and row >= 0)
        self.switch_up_button.setEnabled(row > 0)
        self.switch_down_button.setEnabled(0 <= row < count - 1)

    def move_switch_position(self, direction):
        row = self.switch_positions.currentRow()
        target = row + direction
        if row < 0 or target < 0 or target >= self.switch_positions.count():
            return
        item = self.switch_positions.takeItem(row)
        self.switch_positions.insertItem(target, item)
        self.switch_positions.setCurrentRow(target)
        self._switch_positions_changed()

    def add_switch_position(self):
        items = self._switch_items()
        if len(items) >= 1024:
            return
        number = len(items) + 1
        names = {item.text().strip().casefold() for item in items}
        while f"position {number}" in names:
            number += 1
        neural_index = max(item.data(Qt.ItemDataRole.UserRole) for item in items) + 1
        self._insert_switch_position(f"Position {number}", neural_index)
        self.switch_positions.setCurrentRow(self.switch_positions.count() - 1)
        self._update_switch_position_buttons()
        self._switch_positions_changed()

    def remove_switch_position(self, row):
        if self.switch_positions.count() > 2 and 0 <= row < self.switch_positions.count():
            self.switch_positions.takeItem(row)
            self.switch_positions.setCurrentRow(min(row, self.switch_positions.count() - 1))
            self._update_switch_position_buttons()
            self._switch_positions_changed()

    def _refresh_switch_input_map(self, *, assign_missing=False, update_choices=True):
        from .capture_inputs_ui import input_sources
        from PySide6.QtCore import QSize
        active = (self.switch_mode.currentData() == "inputs")
        sources = input_sources(self)
        items = self._switch_items()
        blocker = QSignalBlocker(self.switch_positions)
        assigned = {item.data(Qt.ItemDataRole.UserRole + 1) for item in items}
        for item in items:
            widget = self.switch_positions.itemWidget(item)
            if not active:
                if widget is not None:
                    self.switch_positions.removeItemWidget(item)
                    widget.hide()
                    widget.deleteLater()
                if not item.flags() & Qt.ItemFlag.ItemIsEditable:
                    item.setFlags(item.flags() | Qt.ItemFlag.ItemIsEditable)
                if item.sizeHint() != QSize():
                    item.setSizeHint(QSize())
                continue
            if not item.flags() & Qt.ItemFlag.ItemIsEditable:
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsEditable)
            channel = item.data(Qt.ItemDataRole.UserRole + 1)
            if channel is None and assign_missing:
                channel = next((s["channel"] for s in sources if s["channel"] not in assigned), None)
                item.setData(Qt.ItemDataRole.UserRole + 1, channel)
                assigned.add(channel)
            if widget is None:
                widget = SwitchInputOverlay()
                widget.input_combo.setAccessibleName(f"Input for {item.text()}")
                widget.input_combo.currentIndexChanged.connect(lambda _, item=item, combo=widget.input_combo: self._switch_input_changed(item, combo.currentData()))
                self.switch_positions.setItemWidget(item, widget)
            combo = widget.input_combo
            with QSignalBlocker(combo):
                if update_choices or combo.count() == 0:
                    combo.clear()
                    combo.addItem("Choose input", None)
                    for source in sources:
                        combo.addItem(f"{source['name']} · input {source['channel']}", source["channel"])
                    if channel is not None and combo.findData(channel) < 0:
                        combo.addItem(f"Input {channel} (not configured)", channel)
                combo.setCurrentIndex(max(0, combo.findData(channel)))
                used = {other.data(Qt.ItemDataRole.UserRole + 1) for other in items if other is not item}
                for index in range(1, combo.count()):
                    combo.model().item(index).setEnabled(combo.itemData(index) not in used)
        blocker.unblock()

    def _switch_position_name_changed(self, item, text):
        with QSignalBlocker(self.switch_positions):
            item.setText(text)
        self._switch_positions_changed()

    def _switch_input_changed(self, item, channel):
        previous = item.data(Qt.ItemDataRole.UserRole + 1)
        if channel is not None and any(other is not item and other.data(Qt.ItemDataRole.UserRole + 1) == channel for other in self._switch_items()):
            widget = self.switch_positions.itemWidget(item)
            with QSignalBlocker(widget.input_combo):
                widget.input_combo.setCurrentIndex(max(0, widget.input_combo.findData(previous)))
            return
        self.switch_positions.setCurrentItem(item)
        with QSignalBlocker(self.switch_positions):
            item.setData(Qt.ItemDataRole.UserRole + 1, channel)
        # Keep the popup model and its widgets stable throughout Qt's native
        # selection signal (especially Cocoa); only update availability flags.
        self._refresh_switch_input_map(update_choices=False)
        self.save_control()

    def _switch_planning_changed(self, _index):
        active = self.switch_mode.currentData() == "inputs"
        if active and self.workspace and any(c.get("input_channels") for i, c in enumerate(self.workspace.draft_controls) if i != self.selected_control_index):
            with QSignalBlocker(self.switch_mode):
                self.switch_mode.setCurrentIndex(self.switch_mode.findData("complex"))
            return
        self._refresh_switch_input_map(assign_missing=active)
        self.save_control()

    def _edited_switch(self):
        visual_order = self._switch_items()
        keys = [item.data(Qt.ItemDataRole.UserRole) for item in visual_order]
        previous = control_from_dict(
            self.workspace.draft_controls[self.selected_control_index]
        )
        if isinstance(previous, SwitchSpec):
            previous_order = previous.option_indices or range(len(previous.enum_names))
            if keys == sorted(range(len(previous_order)), key=previous_order.__getitem__):
                names = {key: item.text() for key, item in zip(keys, visual_order)}
                return SwitchSpec(
                    self.control_name.text(),
                    tuple(names[key] for key in range(len(keys))),
                    self.switch_default.currentData(),
                    "complex" if self.switch_mode.currentData() == "inputs" else self.switch_mode.currentData(),
                    previous.option_indices,
                    tuple(item.data(Qt.ItemDataRole.UserRole + 1) for _, item in sorted(zip(keys, visual_order)))
                    if (self.switch_mode.currentData() == "inputs") else None,
                )
        return SwitchSpec(
            self.control_name.text(),
            tuple(item.text() for item in visual_order),
            keys.index(self.switch_default.currentData()),
            "complex" if self.switch_mode.currentData() == "inputs" else self.switch_mode.currentData(),
            input_channels=tuple(item.data(Qt.ItemDataRole.UserRole + 1) for item in visual_order)
            if (self.switch_mode.currentData() == "inputs") else None,
        )

    def save_control(self):
        if not self.workspace or self.busy():
            return
        index = getattr(self, "selected_control_index", -1)
        if not 0 <= index < len(self.workspace.draft_controls):
            return
        previous = self.workspace.draft_controls[index]
        try:
            if self.control_kind.currentData() == "switch":
                control = self._edited_switch()
            else:
                control = KnobSpec(
                    self.control_name.text(),
                    self.control_min.value(),
                    self.control_max.value(),
                    self.control_step.value(),
                    self.control_default.value(),
                    is_gain=self.control_gain.isChecked(),
                    sampling_bias=self.control_bias.currentData(),
                    clean_volume=self.control_clean_volume.isChecked(),
                    mute_at_min=self.control_mute_min.isChecked(),
                    mute_at_max=self.control_mute_max.isChecked(),
                )
            after = control.to_dict()
            self.control_error.hide()
            if after == previous:
                return
            candidate = list(self.workspace.draft_controls)
            candidate[index] = after
            validate_knobs([control_from_dict(data) for data in candidate])
            if previous["name"] != after["name"]:
                self.workspace.rename_control(previous["name"], after["name"])
                self.session = None
                self._audio_hold_key = None
            self.workspace.draft_controls[index] = after
            if isinstance(control, SwitchSpec):
                self.workspace.update_switch_display_order(control)
        except ValueError as error:
            self.control_error.setText(str(error))
            self.control_error.show()
            return
        self.workspace.save()
        self.control_strip.set_controls(
            [control_from_dict(data) for data in self.workspace.draft_controls], index
        )
        self._refresh_plan_rules()
        if isinstance(control, SwitchSpec) and control.option_indices is None:
            # Updating QListWidgetItem metadata emits itemChanged. Suppress
            # reentrant partial saves while rebasing original neural indices
            # after the user reorders positions.
            from PySide6.QtCore import QSignalBlocker

            blocker = QSignalBlocker(self.switch_positions)
            try:
                for row, item in enumerate(self._switch_items()):
                    item.setData(Qt.ItemDataRole.UserRole, row)
            finally:
                blocker.unblock()
            self._refresh_switch_defaults(control.default)
        excluded = {"name", "option_indices"}
        if {k: v for k, v in previous.items() if k not in excluded} != {
            k: v for k, v in after.items() if k not in excluded
        }:
            self.refresh_recommendation(True)

    def remove_control(self, index=None):
        if index is None:
            index = getattr(self, "selected_control_index", -1)
        if self.workspace and index >= 0 and not self.busy():
            removed = self.workspace.draft_controls.pop(index)["name"]
            self.workspace.preferences["draft_plan_rules"] = [
                rule.model_dump(mode="json") for rule in self.workspace.plan_rules()
                if removed not in rule.controls
            ]
            self.selected_control_index = min(index, len(self.workspace.draft_controls) - 1)
            self.refresh_controls(refresh_recommendation=False)
            self.refresh_recommendation(True)
            self.workspace.save()

    def _sampling_method_changed(self, *_):
        if self._loading or not self.workspace or self.busy():
            return
        # Recalculate fields immediately when a sampling method is selected.
        self.refresh_recommendation(True)

    def _training_capture_count_changed(self, *_):
        """Keep validation at a quarter of training when training is edited.

        Do not overwrite a manually edited validation count on unrelated edits.
        Switch-only plans continue to use their repeated-audio validation policy.
        """
        if self._loading or not self.workspace:
            return
        if self.capture_kind.currentData() == "static":
            return
        controls = [
            control_from_dict(c) for c in self.workspace.draft_controls
        ]
        if any(isinstance(c, KnobSpec) and not c.clean_volume for c in controls):
            from nam.capture.params import validation_for_training

            target = validation_for_training(self.n_train.value())
            self.n_validation.blockSignals(True)
            try:
                # The old training split may have imposed a lower validation
                # maximum. Restore the UI ceiling before recalculating limits.
                self.n_validation.setRange(0, 1000000)
                self.n_validation.setValue(target)
            finally:
                self.n_validation.blockSignals(False)
        self._sync_capture_limits()

    def _sync_capture_limits(self, *_):
        """Bound both Capture Plan spinboxes to feasible, distinct settings.

        Training has priority when controls change; editing either spinbox
        recomputes the maximum of the other without resetting manual choices.
        Signals are blocked while updating ranges to avoid recursive changes.
        """
        if self._loading or not self.workspace:
            return
        if self.capture_kind.currentData() == "static":
            return
        try:
            controls = [
                control_from_dict(c) for c in self.workspace.draft_controls
            ]
            if not controls:
                return
            requested_train = self.n_train.value()
            requested_validation = self.n_validation.value()

            rules = [r for r in self.workspace.plan_rules() if r.kind == "avoid"]
            include_default = self.include_default_as_additional_capture.isChecked()

            def limits():
                if rules:
                    combinations, train_cap, _ = rule_capture_limits(
                        controls, rules, include_default_as_additional_capture=include_default
                    )
                    if all(isinstance(c, SwitchSpec) for c in controls):
                        return combinations, combinations, combinations, combinations, combinations, True
                    train = min(max(combinations, requested_train), train_cap)
                    _, _, val_cap = rule_capture_limits(
                        controls, rules, train, include_default_as_additional_capture=include_default
                    )
                    validation = min(requested_validation, val_cap)
                    if validation < combinations:
                        validation = 0
                    _, train_cap, val_cap = rule_capture_limits(
                        controls, rules, train, validation,
                        include_default_as_additional_capture=include_default,
                    )
                    return combinations, train_cap, val_cap, train, validation, False
                capacity, _, combinations = capture_grid_limits(controls)
                if all(isinstance(c, SwitchSpec) for c in controls):
                    # Separate validation audio repeats every categorical state.
                    maximum = capacity * combinations
                    return maximum, maximum, maximum, maximum, maximum, True
                train = min(max(combinations, requested_train), capacity * combinations)
                _, validation_max = capture_count_maxima(
                    controls, train, 0, include_default
                )
                validation = min(requested_validation, validation_max)
                if 0 < validation < combinations:
                    validation = 0
                train_max, validation_max = capture_count_maxima(
                    controls, train, validation, include_default
                )
                return combinations, train_max, validation_max, train, validation, False

            train_min, train_max, validation_max, train, validation, switches_only = (
                run_calculation(self, limits)
            )
        except ValueError:
            return

        # Qt QSpinBox is a bounded C++ int. Extremely fine multidimensional
        # grids can exceed it even though Python integers do not overflow.
        ui_limit = 1000000
        train_min = min(train_min, ui_limit)
        train_max = min(max(train_min, train_max), ui_limit)
        validation_max = min(max(0, validation_max), ui_limit)
        train = min(train, ui_limit)
        validation = min(validation, ui_limit)
        for field in (self.n_train, self.n_validation):
            field.blockSignals(True)
        try:
            self.n_train.setRange(train_min, train_max)
            self.n_train.setValue(train)
            self.n_validation.setRange(0, validation_max)
            self.n_validation.setValue(validation)
            if switches_only:
                self.n_validation.setRange(train, train)
        finally:
            for field in (self.n_train, self.n_validation):
                field.blockSignals(False)

    def refresh_recommendation(self, autofill=False):
        if not self.workspace:
            return
        if self.capture_kind.currentData() == "static":
            count = len(self.workspace.preferences["static_captures"])
            self.recommendation.setText(
                f"{count} named A2 model(s). Each records its own training signal and the fixed validation signal. Add and name captures in the next step."
            )
            return
        controls = [control_from_dict(c) for c in self.workspace.draft_controls]
        if not controls:
            self.recommendation.setText("Add at least one control to build a plan.")
            return
        rules = [r for r in self.workspace.plan_rules() if r.kind == "avoid"]
        include_default = self.include_default_as_additional_capture.isChecked()

        def recommendations():
            recommendation = capture_recommendations(
                controls, include_default_as_additional_capture=include_default,
                lhs_method=self.lhs_method.currentData()
            )
            if rules:
                combinations, capacity, _ = rule_capture_limits(
                    controls, rules,
                    include_default_as_additional_capture=include_default,
                )
                train, val, old_combinations = recommendation
                train = min(capacity, max(combinations, train // old_combinations * combinations))
                _, _, val_cap = rule_capture_limits(
                    controls, rules, train,
                    include_default_as_additional_capture=include_default,
                )
                from nam.capture.params import validation_for_training

                val = min(val_cap, validation_for_training(train))
                recommendation = train, val if val >= combinations else 0, combinations
            return recommendation, corner_capture_count(controls, rules=rules)

        try:
            (train, val, combinations), count = run_calculation(self, recommendations)
        except ValueError as error:
            self.recommendation.setText(str(error))
            return
        if all(isinstance(c, SwitchSpec) for c in controls) and val == 0:
            val = train
        note = (
            " The capture grid has no free non-corner/default settings for "
            "held-out validation; use a finer knob step to enable it."
            if val == 0 and any(isinstance(c, KnobSpec) and not c.clean_volume for c in controls)
            else ""
        )
        self.recommendation.setText(
            f"Suggested: {train} sampled training + {val} validation captures, "
            f"plus {'1 default + ' if include_default and any(isinstance(c, KnobSpec) and not c.clean_volume for c in controls) else ''}"
            f"up to {count} corners.\n"
            f"{combinations} Complex Switch combination(s); Simple Switches share the sampling plan. Validation targets 25% of training captures, subject to available combinations. Each enabled split covers every Complex combination. Counts account for actual control positions and are starting guidelines, not an accuracy guarantee.{note}"
        )
        if autofill:
            for field in (self.n_train, self.n_validation):
                field.blockSignals(True)
            try:
                self.n_train.setRange(1, 1000000)
                self.n_validation.setRange(0, 1000000)
                self.n_train.setValue(train)
                self.n_validation.setValue(val)
            finally:
                for field in (self.n_train, self.n_validation):
                    field.blockSignals(False)
        # An existing captured plan should not be silently marked "changed"
        # just because its historical capture split exceeds new grid limits.
        # User edits and new plans still get the live constraints.
        if autofill or not self.workspace.project.entries:
            self._sync_capture_limits()
        else:
            # Selecting Custom before supplying its WAV is a valid editing
            # state. plan_changed() may reject the missing file; that must not
            # abort a preference change or leave the input picker disabled.
            try:
                changed = self.workspace.plan_changed()
            except ValueError:
                changed = True
            if changed:
                self._sync_capture_limits()
        if autofill:
            self.save_preferences()

    def _default_capture_toggled(self, *_):
        if self._loading or not self.workspace:
            return
        # A legacy plan has no stored policy. Only an explicit edit to the
        # checkbox should make the option itself trigger plan regeneration.
        self.workspace.preferences["_include_default_capture_touched"] = True
        self.save_preferences()
        self._sync_capture_limits()

    def save_training_numeric_preferences(self, *_):
        # A nested Qt event loop can handle the mouse release before the spin
        # box finishes handling the press, leaving its repeat timer active.
        self.save_preferences(refresh_capture_recommendation=False)

    def save_preferences(self, *_, refresh_capture_recommendation=True):
        if self._loading or not self.workspace or self.busy():
            return
        prefs = self.workspace.preferences
        # Do not let hidden Active Learning survive from an old project or
        # programmatic combo change; retain all code for later re-enabling.
        if self.mode.currentData() != "normal":
            self.mode.blockSignals(True)
            self.mode.setCurrentIndex(self.mode.findData("normal"))
            self.mode.blockSignals(False)
        for field, key in (
            (self.n_train, "n_train"),
            (self.n_validation, "n_validation"),
            (self.seed, "seed"),
            (self.rounds, "rounds"),
            (self.additions, "additions"),
            (self.epochs, "epochs"),
        ):
            prefs[key] = field.value()
        from .workspace import recommended_epochs

        previous_type = prefs["capture_type"]
        next_type = self.capture_kind.currentData()
        previous_input = prefs["input_mode"]
        next_input = self.signal_mode.currentData()
        current_epochs = self.epochs.value()
        prefs[previous_type + "_epochs"] = current_epochs
        prefs[previous_type + "_input_mode"] = previous_input
        if previous_type != next_type:
            next_input = prefs.get(
                next_type + "_input_mode",
                "trunc" if next_type == "parametric" else "standard",
            )
            self.signal_mode.blockSignals(True)
            self.signal_mode.setCurrentIndex(
                max(0, self.signal_mode.findData(next_input))
            )
            self.signal_mode.blockSignals(False)
            prefs["epochs"] = prefs.get(
                next_type + "_epochs", recommended_epochs(next_type, next_input)
            )
            self.epochs.blockSignals(True)
            self.epochs.setValue(prefs["epochs"])
            self.epochs.blockSignals(False)
        elif (
            next_type == "parametric"
            and previous_input != next_input
            and current_epochs == recommended_epochs("parametric", previous_input)
        ):
            # Update the recommendation only while the user is still using the
            # previous suggested value. Never overwrite a custom epoch budget.
            prefs["epochs"] = recommended_epochs("parametric", next_input)
            prefs["parametric_epochs"] = prefs["epochs"]
            self.epochs.blockSignals(True)
            self.epochs.setValue(prefs["epochs"])
            self.epochs.blockSignals(False)
        prefs[next_type + "_input_mode"] = next_input
        old_options = self.workspace.training_options(previous_type)
        batch_key = "static_batch_size" if previous_type == "static" else "batch_size"
        prefs[batch_key] = self.batch_size.value()
        prefs["advanced_" + previous_type] = {
            key: (
                field.currentData()
                if isinstance(field, QComboBox)
                else (
                    field.isChecked() if isinstance(field, QCheckBox) else field.value()
                )
            )
            for key, field in self.advanced_fields.items()
        }
        advanced = prefs["advanced_" + previous_type]
        # The GUI displays the actual activation. Keep the existing serialized
        # default alias (or an already explicit default) so simply opening or
        # saving a project cannot invalidate its frozen training fingerprint.
        from .recipes import legacy_hypernetwork_activation
        if (advanced["hypernetwork_activation"] == legacy_hypernetwork_activation(advanced["hypernetwork_recipe"])
                and old_options["hypernetwork_activation"] != advanced["hypernetwork_activation"]
                and (advanced["hypernetwork_recipe"] != "FiLMA2 Neural"
                     or old_options["hypernetwork_activation"] == "default")):
            advanced["hypernetwork_activation"] = "default"
        advanced["training_seed"] = int(self.advanced_fields["training_seed"].value())
        for key in ("fast_cpu_mrstft", "fast_cpu_autotune"):
            if key in old_options:
                prefs["advanced_" + previous_type][key] = old_options[key]
        from .cadences import preserve_unchanged_cadences

        prefs["advanced_" + previous_type] = preserve_unchanged_cadences(
            self.workspace, old_options, prefs["advanced_" + previous_type]
        )
        if previous_type != next_type:
            next_key = "static_batch_size" if next_type == "static" else "batch_size"
            self.batch_size.blockSignals(True)
            self.batch_size.setValue(prefs[next_key])
            self.batch_size.blockSignals(False)
            self.load_advanced_options(next_type)
        prefs.update(
            capture_type=self.capture_kind.currentData(),
            mode="normal",  # Active Learning remains implemented but unavailable.
            device=self.accelerator.currentData(),
            cloud_training_engine=self.cloud_training_engine.currentData(),
            corners=self.corners.isChecked(),
            include_default_as_additional_capture=(
                self.include_default_as_additional_capture.isChecked()
            ),
            lhs_method=self.lhs_method.currentData(),
            validation_method=self.validation_method.currentData(),
            input_mode=self.signal_mode.currentData(),
            signal_strategy=self.signal_strategy.currentData(),
            chunk_seconds=self.chunk_seconds.value(),
            anchor_seconds=self.anchor_seconds.value(),
        )
        self._refresh_chunk_duration_limit()
        static = prefs["capture_type"] == "static"
        self._refresh_engine_settings()
        self._diagram()
        self.metadata_editor.set_name_visible(not static)
        self.batch_size.setToolTip(
            "16 matches the official NAM trainer default for static models. Reduce it if GPU memory is insufficient."
            if static
            else "16 matches the official A2 recipe. Reduce it if GPU memory is insufficient."
        )
        self.control_card.setVisible(not static)
        self.plan_card.setVisible(not static)
        self.rules_card.setVisible(not static)
        self.model_format.setText(
            ("Model format: A2 Full + Lite nested · one standard .nam per named capture"
             if self.advanced_fields["a2_flavor"].currentData() == "packed" else f"Model format: A2 {self.advanced_fields['a2_flavor'].currentText()} · one standard .nam per named capture")
            if static
            else ("Model format: ParametricSlimmableContainer · Full + Lite in one .pnam file"
                  if self.advanced_fields["a2_flavor"].currentData() == "packed" else f"Model format: {self.advanced_fields['a2_flavor'].currentText()} in one .pnam file")
        )
        self.mode.setEnabled(not static)
        for widget in (
            self.n_train, self.n_validation, self.seed, self.lhs_method,
            self.validation_method, self.corners,
            self.include_default_as_additional_capture,
        ):
            widget.setEnabled(not static)
        self.training_title.setText(
            "Train your A2 batch." if static else "Train your ParametricSlimmableContainer."
        )
        for widget in (
            self.mode,
            self.n_train,
            self.n_validation,
            self.seed,
            self.lhs_method,
            self.validation_method,
            self.corners,
            self.include_default_as_additional_capture,
            self.rounds,
            self.additions,
        ):
            self.plan_form.setRowVisible(
                widget, not static and widget not in (self.mode, self.rounds, self.additions)
            )
        self.rounds.setEnabled(False)
        self.additions.setEnabled(False)
        # Switch-only plans already enumerate every state; no extra distinct
        # capture setting is available for the default.
        self.include_default_as_additional_capture.setEnabled(
            not static and any(
                control_from_dict(c).__class__ is KnobSpec
                and not control_from_dict(c).clean_volume
                for c in (self.workspace.draft_controls if self.workspace else [])
            )
        )
        self.workspace.save()
        if refresh_capture_recommendation:
            self.refresh_recommendation()
        self.refresh_rate_preview()
        self.refresh_training_presets(kind=next_type)
        custom = prefs["input_mode"] == "custom"
        self.custom_button.setEnabled(custom)
        self.signal_form.setRowVisible(self.custom_label, custom)
        self.signal_form.setRowVisible(self.custom_button, custom)
        self.signal_form.setRowVisible(self.signal_strategy, not static)
        chunked = not static and prefs["signal_strategy"] == "chunks"
        self.signal_form.setRowVisible(self.anchor_seconds, chunked)
        self.signal_form.setRowVisible(self.chunk_seconds, chunked)
        self.custom_label.setText("Bundled Faverooo stimulus" if prefs["input_mode"] == "faverooo" else prefs.get("custom_input") or "No custom file selected")

    def apply_plan(self, *, for_capture=False):
        if not self.workspace or self.busy():
            return False
        self.save_preferences()
        original_capture_settings = {
            key: self.workspace.preferences.get(key)
            for key in ("capture_level_dbfs", "pending_calibration")
        }
        # Opening or training an existing dataset must not replace the physical
        # references of its recordings with the current computer's audio setup.
        use_current_calibration = for_capture or not self.workspace.project.captured_entries()
        if use_current_calibration:
            self.prepare_capture_setup()
        prior_chunk_signature = self.workspace.preferences.get("chunk_applied_settings")
        try:
            if self.workspace.plan_changed():
                if self.workspace.project.captured_entries():
                    answer = QMessageBox.question(
                        self,
                        "Update the capture plan?",
                        "The plan or capture setup changed. Matching recordings are reused. Other takes stay on disk and are skipped. Continue?",
                    )
                    if answer != QMessageBox.StandardButton.Yes:
                        for key, value in original_capture_settings.items():
                            if value is None:
                                self.workspace.preferences.pop(key, None)
                            else:
                                self.workspace.preferences[key] = value
                        self.workspace.save()
                        return False
                self.session = None
                self._audio_hold_key = None
                workspace = self.workspace
                pending = copy(workspace)
                pending.preferences = deepcopy(workspace.preferences)
                pending.draft_controls = deepcopy(workspace.draft_controls)
                run_calculation(self, pending.generate_plan)
                workspace.project = pending.project
                workspace.preferences = pending.preferences
                workspace.draft_controls = pending.draft_controls
                if use_current_calibration:
                    self.remember_capture_calibration()
            elif prior_chunk_signature != self.workspace.preferences.get("chunk_applied_settings"):
                # Save the verified content signature for a migrated legacy plan.
                self.workspace.save()
            self.refresh_captures()
            return True
        except Exception as error:
            self.notify_error(error)
            return False

    def _model_format_label(self):
        self.model_format = label(
            "Model format: ParametricSlimmableContainer · Full + Lite in one .pnam file", "eyebrow"
        )
        self.model_format.setMinimumHeight(26)
        return self.model_format

    def save_metadata(self, metadata):
        if self.workspace and not self._loading:
            if self.worker is not None:
                # The worker saves its own project snapshot. Commit the latest
                # edit after it finishes to avoid overwriting capture results.
                self._pending_capture_metadata = dict(metadata)
                return
            previous = self.workspace.project.user_metadata.get("modeled_by")
            author = metadata.get("modeled_by")
            if author and author != previous:
                self.settings.setValue("last_model_author", author)
            self.workspace.project.user_metadata = dict(metadata)
            if self.workspace.preferences["capture_type"] == "static":
                # Edited Train fields are authoritative for the batch. Retain
                # unexposed legacy metadata, while names come from Capture.
                keys = set(self.metadata_editor.fields) - {"name"}
                for capture in self.workspace.preferences["static_captures"]:
                    capture["metadata"] = {
                        k: v
                        for k, v in capture.get("metadata", {}).items()
                        if k not in keys
                    }
                for entry in self.workspace.project.entries:
                    entry.user_metadata = {
                        k: v for k, v in entry.user_metadata.items() if k not in keys
                    }
            self.workspace.save()

    def edit_static_inputs(self):
        if not self.workspace or not self._static_edit_id or self.busy():
            return
        from .capture_inputs_ui import CaptureInputsDialog, interface_channels, input_sources
        entry = next(e for e in self.workspace.project.entries if e.capture_id == self._static_edit_id)
        base_id = entry.take_group or entry.capture_id
        capture = next(c for c in self.workspace.preferences["static_captures"] if c["id"] == base_id)
        chosen = {s["channel"]: s for s in capture.get("inputs", [])}
        sources = [{**s, **chosen.get(s["channel"], {}), "selected": not chosen or s["channel"] in chosen}
                   for s in input_sources(self)]
        dialog = CaptureInputsDialog(self, interface_channels(self), sources, select=True)
        if dialog.exec():
            try:
                self.workspace.set_static_inputs(base_id, dialog.sources)
                self.session = None
                self.refresh_captures()
            except Exception as error:
                self.notify_error(error)

    def _capture_repeat_changed(self, checked):
        if self.workspace and not self._loading:
            self.workspace.preferences["repeat_capture_reference"] = checked
            self.workspace.save()
            self.apply_plan()

    def _capture_passes_changed(self):
        if self.workspace and not self._loading and not self.busy():
            self.workspace.preferences["capture_passes"] = self.capture_passes.currentData()
            self.workspace.save()

    def _capture_order_changed(self):
        if self.workspace and not self._loading and not self.busy():
            self.workspace.preferences["capture_order"] = self.capture_order.currentData()
            self.workspace.save()
            self.refresh_captures()

    def add_static(self):
        if not self.workspace or self.busy():
            return
        name, ok = QInputDialog.getText(
            self, "Add static capture", "Model/capture name"
        )
        if ok:
            try:
                from .capture_inputs_ui import CaptureInputsDialog, interface_channels, input_sources
                sources = input_sources(self)
                if len(sources) > 1:
                    dialog = CaptureInputsDialog(self, interface_channels(self), sources, select=True)
                    if not dialog.exec():
                        return
                    sources = dialog.sources
                else:
                    sources = None
                capture = self.workspace.add_static_capture(name, inputs=sources)
                self.refresh_captures()
                self.select_static_id(capture["id"] + "-in" + str(sources[0]["channel"]) if sources else capture["id"])
            except Exception as error:
                self.notify_error(error)

    def rename_static(self):
        if self.workspace and self._static_edit_id and not self.busy():
            try:
                capture_id = self._static_edit_id
                self.workspace.rename_static_capture(
                    capture_id, self.static_name.text()
                )
                self.refresh_captures()
                self.select_static_id(capture_id)
            except Exception as error:
                self.notify_error(error)

    def delete_static(self):
        row = self.capture_table.currentRow()
        workspace = self.workspace
        if (
            not self.delete_static_button.isEnabled()
            or not 0 <= row < len(self._capture_entries)
        ):
            return
        entry = self._capture_entries[row]
        dialog = QMessageBox(self)
        dialog.setIcon(QMessageBox.Icon.Warning)
        dialog.setWindowTitle("Delete static capture")
        dialog.setText(f"Remove ‘{entry.capture_name or 'Capture'}’ from the capture list?")
        dialog.setTextFormat(Qt.TextFormat.PlainText)
        delete_wavs = QCheckBox("Also delete the training and validation WAVs from disk", dialog)
        dialog.setCheckBox(delete_wavs)
        confirm = dialog.addButton("Delete", QMessageBox.ButtonRole.DestructiveRole)
        dialog.addButton(QMessageBox.StandardButton.Cancel)
        dialog.setDefaultButton(QMessageBox.StandardButton.Cancel)
        dialog.exec()
        if (
            dialog.clickedButton() is not confirm
            or self.workspace is not workspace
            or not self.delete_static_button.isEnabled()
        ):
            return

        try:
            warnings = workspace.remove_static_capture(
                entry.capture_id, delete_wavs=delete_wavs.isChecked()
            )
        except Exception as error:
            self.notify_error(error)
            return
        if self.session is not None:
            self._get_session()
        self._confirmed_capture = None
        self.rig_ready.setChecked(False)
        self.capture_progress.setValue(0)
        self.refresh_captures()
        self.capture_status.setText("Static capture removed.")
        if warnings:
            self.notify_error(
                "Capture removed. Some WAVs could not be deleted:\n" + "\n".join(warnings)
            )

    def select_static_id(self, capture_id):
        row = next(
            (
                i
                for i, e in enumerate(self._capture_entries)
                if e.capture_id == capture_id
            ),
            None,
        )
        if row is not None:
            self.capture_table.selectRow(row)
            self.select_capture()

    def save_capture_columns(self, *_):
        if self._capture_table_kind:
            self.settings.setValue(
                "capture_columns/" + self._capture_table_kind,
                self.capture_table.horizontalHeader().saveState(),
            )

    def _capture_warnings(self, entry):
        from nam.capture.output_gain import is_volume_calibration_minimum

        volume_minimum = self.workspace is not None and is_volume_calibration_minimum(
            self.workspace.project, entry
        )
        return [
            m
            for m in (entry.qa.messages + entry.qa.recheck_messages if entry.qa else [])
            if "loopback and amp-return" not in m.lower()
            and not (m.startswith("Delay ") and "project's typical" in m)
            and not (volume_minimum and m.startswith("Capture is near-silent "))
        ]

    def _capture_metrics(self, entry):
        qa = entry.qa
        warnings = self._capture_warnings(entry)
        delay = (
            entry.delay
            if entry.delay is not None
            else (qa.loopback_delay if qa else None)
        )
        latency = "—"
        if entry.validation_from_tail and qa and qa.imported_delay is not None:
            latency = f"{qa.imported_delay} samples (imported)"
        elif delay is not None and not entry.validation_from_tail:
            # The stored shift was applied to the audio, so undo it to recover
            # the fractional label: shift = rounded_delay - fractional_delay.
            # A legacy loopback-only fallback is already a measured delay.
            fraction = qa.subsample_shift if qa and entry.delay is not None else None
            latency = (
                f"{delay - fraction:.3f} samples"
                if fraction is not None
                else f"{delay} samples"
            )
        peak = f"{qa.peak:.1f}" if qa and qa.peak is not None else "—"
        if qa and qa.recheck_unavailable:
            warnings = warnings + ["Re-check limited: " + "; ".join(qa.recheck_unavailable)]
        return latency, peak, " / ".join(warnings) or "—"

    def refresh_captures(self):
        if not self.workspace:
            return
        from .capture_order import order_captures

        project = self.workspace.project
        blocker = QSignalBlocker(self.capture_order)
        self.capture_order.setCurrentIndex(max(0, self.capture_order.findData(self.workspace.preferences.get("capture_order", "controls"))))
        blocker.unblock()
        with QSignalBlocker(self.capture_repeat):
            self.capture_repeat.setChecked(self.workspace.preferences.get("repeat_capture_reference", False))
        with QSignalBlocker(self.capture_passes):
            self.capture_passes.setCurrentIndex(max(0, self.capture_passes.findData(
                self.workspace.preferences.get("capture_passes", 1)
            )))
        self.capture_passes.setEnabled(not self.busy())
        self.capture_repeat.setVisible(project.capture_type == "parametric")
        self.capture_repeat.setEnabled(not self.busy())
        self.capture_order.setEnabled(self.worker is None and project.capture_type == "parametric")
        self.volume_check_button.setVisible(
            project.output_gain_state.get("screen_decision") == "warning"
        )
        static = project.capture_type == "static"
        for action in self.mark_capture_actions:
            action.setVisible(not static)
        self.scene.setVisible(not static)
        self.static_card.setVisible(static)
        self.load_capture_button.setVisible(static)
        if static:
            self.record_button.setText("Record")
        if self.worker is None:
            self.capture_status.setText(
                "Select a named capture to record, or load one or more WAV returns for the input selected in Plan (automatic alignment)."
                if static
                else ""
            )
        self.rig_ready.setText(
            "My rig is set for this named capture"
            if static
            else "My rig matches the control positions shown above"
        )
        if static:
            required = {e.y_path for e in self.workspace.training_capture_entries()}
            groups = [
                [e for e in group if e.y_path in required]
                for group in self.workspace.static_groups()
            ]
            entries = [
                next((e for e in group if e.status != "captured"), group[0])
                for group in groups
            ]
            headers = ["Name", "Status", "Latency", "Peak (dBFS)", "Tags/Warnings", "Passes", "Replicate ESR"]
        else:
            planned_entries = tuple(project.entries)
            from nam.capture.input_routes import display_take_groups, input_selector
            controls = [c for c in project.control_specs() if not getattr(c, "input_channels", None)]
            entries = run_calculation(
                self, lambda: order_captures(planned_entries, controls, self.capture_order.currentData())
            )
            take_groups = display_take_groups(project, entries)
            entries = [next((e for e in take if e.status != "captured"), take[0]) for take in take_groups]
            selector = input_selector(project)
            headers = [
                "Type",
                "Control settings",
                "Status",
                "Latency",
                "Peak (dBFS)",
                "Tags/Warnings",
                "Passes",
                "Replicate ESR",
            ]
        self._capture_entries = entries
        self._capture_filter_groups = groups if static else take_groups
        self._capture_filter_rows = []
        control = self.capture_filter_control.currentData()
        with QSignalBlocker(self.capture_filter_control):
            self.capture_filter_control.clear()
            self.capture_filter_control.addItem("All controls", None)
            if not static:
                for spec in project.control_specs():
                    self.capture_filter_control.addItem(spec.name, spec.name)
            self.capture_filter_control.setCurrentIndex(max(0, self.capture_filter_control.findData(control)))
        for widget in self._capture_filters[:3]:
            widget.setEnabled(not static and self.worker is None)
        for widget in self._capture_filters[3:]:
            widget.setEnabled(self.worker is None)
        # Legacy captures can store params with Linear Volume (or a fixed
        # switch) appended last. Present the current rig-control order without
        # changing the stored settings, filenames or recorded WAV paths.
        control_order = {
            control.name: index
            for index, control in enumerate(project.control_specs())
        }
        knob_ranges = {
            control.name: (control.min, control.max)
            for control in project.control_specs()
            if isinstance(control, KnobSpec)
        } if not static else {}
        self.capture_table.blockSignals(True)
        header = self.capture_table.horizontalHeader()
        header.blockSignals(True)
        kind = "static" if static else "parametric"
        changed_kind = self._capture_table_kind != kind
        self._capture_table_kind = kind
        self.capture_table.setColumnCount(len(headers))
        self.capture_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Interactive
        )
        self.capture_table.setHorizontalHeaderLabels(headers)
        if changed_kind:
            sizes = (160, 85, 230, 115, 280, 70, 105) if static else (70, 220, 85, 200, 110, 230, 70, 105)
            for column, width in enumerate(sizes):
                header.resizeSection(column, width)
            saved = self.settings.value("capture_columns/" + kind)
            if saved is not None:
                header.restoreState(saved)
            header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        header.blockSignals(False)
        row_keys = tuple(
            entry.capture_id if static else (
                entry.split, entry.index, tuple(sorted(entry.params.items()))
            )
            for entry in entries
        )
        if changed_kind or row_keys != self._capture_row_keys:
            self.capture_table.clearContents()
            self.capture_table.setRowCount(len(entries))
            self._capture_row_keys = row_keys
        for row, entry in enumerate(entries):
            if static:
                group = groups[row]
                metrics = [(e.split.title(), self._capture_metrics(e)) for e in group]
                columns = [
                    entry.capture_name or "Capture",
                    (
                        "Captured"
                        if all(e.status == "captured" for e in group)
                        else "Pending"
                    ),
                ]
                columns += [
                    " | ".join(
                        f"{split}: {values[i]}"
                        for split, values in metrics
                        if values[i] != "—"
                    )
                    or "—"
                    for i in range(3)
                ]
            else:
                params = ", ".join(
                    (
                        f"{name}={format_knob_value(value, *knob_ranges[name])}"
                        if name in knob_ranges and isinstance(value, (float, int))
                        else f"{name}={value:g}"
                        if isinstance(value, (float, int))
                        else f"{name}={value}"
                    )
                    for name, value in sorted(
                        {k: v for k, v in entry.params.items() if selector is None or k != selector.name}.items(),
                        key=lambda item: control_order.get(item[0], len(control_order)),
                    )
                )
                columns = [
                    "Drift check" if entry.user_metadata.get("drift_reference") else "Volume" if entry.split == "gain" else entry.split.title(),
                    params,
                    entry.status.title(),
                    *self._capture_metrics(entry),
                ]
                from nam.capture.input_routes import simultaneous_entries, entry_channel
                take = take_groups[row]
                if len(take) > 1:
                    columns[1] += " · " + ", ".join(
                        f"{e.params[selector.name]} ← input {entry_channel(project, e)}" for e in take
                    )
                    columns[2] = "Captured" if all(e.status == "captured" for e in take) else "Pending"
                    combined = [self._capture_metrics(e) for e in take]
                    columns[3:] = [
                        " | ".join(f"{e.params[selector.name]}: {values[i]}" for e, values in zip(take, combined) if values[i] not in ("—", "")) or "—"
                        for i in range(3)
                    ]
                mark = project.classification_for_entry(entry)
                if mark is not None:
                    warning = "Mute" if mark == "mute" else "Unstable"
                    columns[-1] = (
                        warning if columns[-1] == "—"
                        else f"{warning} / {columns[-1]}"
                    )
            pass_rows = group if static else take
            has_warning = any(
                not message.endswith(VERIFIED_TIMESTAMP_NOTICE)
                for captured in pass_rows for message in self._capture_warnings(captured)
            )
            counts = sorted({
                e.capture_passes or 1 for e in pass_rows
                if e.status == "captured" and not e.synthetic_mute and not e.validation_from_tail
            })
            columns.append(" / ".join(map(str, counts)) if counts else "—")
            replicate_rows = [
                e for e in pass_rows if e.status == "captured" and e.qa
                and e.qa.replicate_esr is not None
            ]
            if len(pass_rows) > 1:
                columns.append(" | ".join(
                    f"{e.input_name or (str(e.params[selector.name]) if not static and selector else e.split.title())}: {e.qa.replicate_esr:.6g}"
                    for e in replicate_rows
                ) or "—")
            else:
                columns.append(f"{replicate_rows[0].qa.replicate_esr:.6g}" if replicate_rows else "—")
            for col, text in enumerate(columns):
                item = self.capture_table.item(row, col)
                if item is None:
                    item = QTableWidgetItem()
                    self.capture_table.setItem(row, col, item)
                if item.text() != text:
                    item.setText(text)
                if item.toolTip() != text:
                    item.setToolTip(text)
                running = (
                    self.worker is not None
                    and entry.y_path == getattr(self, "_recorded_capture_path", None)
                    and entry.status != "captured"
                )
                # Running overrides warnings and paints every column, even when selected.
                color = (
                    "#00ff00"
                    if running
                    else "#53aaff"
                    if not static and project.classification_for_entry(entry) is not None
                    else "#ffff00"
                    if has_warning
                    else "#00ffff"
                    if entry.status == "captured"
                    else "#f0f0f0"
                )
                item.setForeground(QColor(color))
                status_col = 1 if static else 2
                if col == status_col and running:
                    item.setText("Running")
            status = self.capture_table.item(row, 1 if static else 2).text()
            self._capture_filter_rows.append((status, has_warning or any(e.qa and e.qa.recheck_unavailable for e in pass_rows) or
                (not static and project.classification_for_entry(entry) is not None)))
        self.capture_table.blockSignals(False)
        selected_status = self.capture_filter_status.currentData()
        with QSignalBlocker(self.capture_filter_status):
            self.capture_filter_status.clear()
            self.capture_filter_status.addItem("All statuses", None)
            for status in sorted({"Captured", "Pending", "Running"} | {r[0] for r in self._capture_filter_rows}):
                self.capture_filter_status.addItem(status, status)
            self.capture_filter_status.setCurrentIndex(max(0, self.capture_filter_status.findData(selected_status)))
        self._apply_capture_filters(reselect=False)
        counted = self.workspace.training_capture_entries()
        completed = sum(e.status == "captured" for e in counted)
        self.capture_summary.setText(
            f"{len(entries)} static model(s) · {completed} of {len(counted)} required signals captured. Validation uses the first 9 seconds."
            if static
            else f"{completed} of {len(counted)} captured · {len(counted) - completed} remaining · "
            f"{sum(e.synthetic_mute for e in project.entries)} Mute captures / "
            f"{len(project.avoided_settings)} Unstable settings (still listed). "
            + ("Alternating high / low gain and volume." if self.capture_order.currentData() == "alternate"
             else self.capture_order.currentText() + ".")
        )
        visible = [i for i in range(len(entries)) if not self.capture_table.isRowHidden(i)]
        if visible:
            row = next(
                (
                    i for i in visible for e in (entries[i],)
                    if e.status != "captured"
                    and (static or project.classification_for_entry(e) is None)
                ),
                visible[-1],
            )
            confirmed = self._confirmed_capture
            if confirmed is not None:
                row = next(
                    (i for i in visible for entry in (entries[i],)
                     if (entry.y_path, entry.params) == confirmed),
                    row,
                )
            self.capture_table.blockSignals(True)
            self.capture_table.selectRow(row)
            self.capture_table.blockSignals(False)
            self.select_capture()
        else:
            self.capture_table.clearSelection()
            self.capture_table.setCurrentCell(-1, -1)
            self._static_edit_id = None
            self.static_name.clear()
            self.rig_ready.setChecked(False)
            self.scene.stop_blink()
            for action in self.mark_capture_actions:
                action.setEnabled(False)
        self.update_enabled()

    def _apply_capture_filters(self, *, reselect=True):
        if not hasattr(self, "_capture_filter_rows") or self.worker is not None:
            return
        from .capture_filters import matches_control
        control = self.capture_filter_control.currentData()
        operator = self.capture_filter_operator.currentText()
        value = self.capture_filter_value.text()
        status = self.capture_filter_status.currentData()
        warning = self.capture_filter_warning.currentData()
        visible = []
        for row, (row_status, row_warning) in enumerate(self._capture_filter_rows):
            show = ((status is None or status == row_status)
                    and (warning is None or warning == row_warning)
                    and any(matches_control(entry.params, control, operator, value)
                            for entry in self._capture_filter_groups[row]))
            self.capture_table.setRowHidden(row, not show)
            if show:
                visible.append(row)
        if reselect and self.capture_table.currentRow() not in visible:
            with QSignalBlocker(self.capture_table):
                self.capture_table.clearSelection()
                if visible:
                    self.capture_table.selectRow(visible[0])
                else:
                    self.capture_table.setCurrentCell(-1, -1)
                    self.rig_ready.setChecked(False)
                    self.scene.stop_blink()
                    for action in self.mark_capture_actions:
                        action.setEnabled(False)
            self.select_capture()
            self.update_enabled()

    def _update_capture_blink(self, *_):
        row = self.capture_table.currentRow()
        if not self.workspace or not 0 <= row < len(self._capture_entries):
            self.scene.stop_blink()
            return
        entry = self._capture_entries[row]
        if self.rig_ready.isChecked():
            self._confirmed_capture = (entry.y_path, dict(entry.params))
            self.scene.stop_blink()
            return
        self._confirmed_capture = None
        previous = self._last_recorded_params
        if previous is None:
            project = self.workspace.project
            recorded = project.captured_entries() + [
                record["entry"] for record in project.unused_recordings.values()
            ]
            def capture_time(take):
                return (take.get("captured_at") if isinstance(take, dict) else take.captured_at) or ""

            if recorded:
                latest = max(recorded, key=capture_time)
                previous = latest["params"] if isinstance(latest, dict) else latest.params
        if previous is None or not entry.params:
            self.scene.stop_blink()
        else:
            self.scene.start_blink(
                (name for name, value in entry.params.items() if previous.get(name) != value),
                previous_values=previous,
            )

    def select_capture(self):
        if (
            self.workspace
            and self.capture_table.selectionModel().hasSelection()
            and 0 <= self.capture_table.currentRow() < len(self._capture_entries)
        ):
            entry = self._capture_entries[self.capture_table.currentRow()]
            can_classify = (
                self.workspace.project.capture_type == "parametric"
                and entry.split in ("train", "validation") and not self.busy()
                and self.workspace.project.classification_for_entry(entry) is None
            )
            for action in (self.mark_mute_button, self.mark_avoid_button):
                action.setEnabled(can_classify)
            if self.workspace.project.capture_type == "static":
                self._static_edit_id = entry.capture_id
                self.static_name.setText(entry.capture_name or "")
            else:
                self._static_edit_id = None
                self.scene.set_controls(
                    [c for c in self.workspace.project.control_specs() if not getattr(c, "input_channels", None)], entry.params
                )
            if self._confirmed_capture != (entry.y_path, entry.params):
                self.rig_ready.setChecked(False)
            self._update_capture_blink()
            if self.workspace.project.capture_type == "static":
                self.record_button.setText("Record")
                self.update_enabled()
                return
            self.record_button.setText(
                "Synthetic Mute — no recording needed"
                if entry.synthetic_mute
                else "Re-record this setting"
                if entry.status == "captured"
                else "Record this setting"
            )
        elif self.workspace and self.workspace.project.capture_type == "static":
            self._static_edit_id = None
            self.static_name.clear()
            self.update_enabled()

    def classify_selected_capture(self, classification):
        """Keep the marked row visible while excluding it from the dataset."""
        if not self.workspace or self.busy():
            return
        project = self.workspace.project
        if project.capture_type != "parametric":
            return
        row = self.capture_table.currentRow()
        if not 0 <= row < len(self._capture_entries):
            return
        entry = self._capture_entries[row]
        if entry.split not in ("train", "validation"):
            return
        if entry.status == "captured" and not entry.synthetic_mute:
            answer = QMessageBox.question(
                self, "Change an already recorded setting?",
                "This capture's recorded WAV will be preserved on disk. "
                "Mark it Mute to use a synthetic silent target, or Avoid "
                "to exclude this setting. Continue?",
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        try:
            from nam.capture.project import classify_capture

            replacement, added = classify_capture(project, entry, classification)
            self.workspace.project = replacement
            if classification == "mute":
                from .synthetic_mute import materialize_synthetic_mutes
                materialize_synthetic_mutes(self.workspace)
            if self.session is not None:
                self.session.project = replacement
            self._confirmed_capture = None
            self.rig_ready.setChecked(False)
            self.workspace.save()
            update_data_json(replacement, self.workspace.directory)
            self.refresh_captures()
            caption = "Mute" if classification == "mute" else "Unstable"
            self.capture_status.setText(
                f"{caption} marked for the selected setting. "
                f"{len(added)} replacement capture(s) added; "
                "existing recordings were preserved."
            )
        except Exception as error:
            self.notify_error(error)

    def load_static_wav(self):
        if self.busy() or not self.workspace or self.workspace.project.capture_type != "static":
            return
        paths, _ = self.choose_open_files(
            "Choose returns for the input selected in Plan (automatic alignment)",
            "WAV audio (*.wav)",
        )
        if not paths:
            return
        workspace = self.workspace
        row = self.capture_table.currentRow()
        selected = self._capture_entries[row] if 0 <= row < len(self._capture_entries) else None
        # Reuse an empty selected mono capture (including the initial Capture 1),
        # but never overwrite an existing take or rename a multi-input group.
        reusable = None
        if selected is not None and not selected.take_group:
            group = [e for e in workspace.project.entries if e.capture_id == selected.capture_id]
            if group and all(e.status == "pending" and not (workspace.directory / e.y_path).exists()
                             for e in group):
                reusable = selected.capture_id

        imported = []
        errors = []
        self.capture_progress.setValue(0)
        for index, path in enumerate(paths):
            identifier = reusable
            created = False
            try:
                # The workspace requires unique case-insensitive names. Preserve
                # the exact filename stem except when a name is already in use.
                used = {c["name"].casefold() for c in workspace.preferences["static_captures"]
                        if c["id"] != identifier}
                stem = Path(path).stem.strip() or "Capture"
                name, suffix = stem, 2
                while name.casefold() in used:
                    name = f"{stem} ({suffix})"
                    suffix += 1
                if identifier is None:
                    identifier = workspace.add_static_capture(name)["id"]
                    created = True
                session = self._get_session()
                session.import_static_return(identifier, path)
                workspace.project = session.project
                if not created:
                    workspace.rename_static_capture(identifier, name)
                    reusable = None
                imported.append(identifier)
                self._recorded_capture_path = next(
                    e.y_path for e in workspace.project.entries
                    if e.capture_id == identifier and e.split == "train"
                )
            except Exception as error:
                # A rejected WAV must not leave a new empty capture in the plan.
                # Preserve other successfully imported takes and continue the batch.
                errors.append(f"{Path(path).name}: {error}")
                self.session = None
                if created:
                    try:
                        workspace.remove_static_capture(identifier, delete_wavs=True)
                    except Exception as cleanup_error:
                        errors.append(f"{Path(path).name}: {cleanup_error}")
            self.capture_progress.setValue(int(100 * (index + 1) / len(paths)))
        self.refresh_captures()
        if imported:
            self.select_static_id(imported[-1])
            self.capture_status.setText(
                f"Imported {len(imported)} WAV(s). Validation uses the first nine seconds. "
                "Replicate ESR is available when the input repeats the same audio at the start and end."
            )
        else:
            self.capture_progress.setValue(0)
        if errors:
            self.notify_error("\n".join(errors))

    def recheck_captures(self):
        if not self.workspace or self.busy() or not self.recheck_captures_button.isEnabled():
            return
        from nam.capture.recheck import recheck_all_captures

        workspace = self.workspace
        snapshot = workspace.project.model_copy(deep=True)
        if self.session is not None:
            self.session.project = workspace.project
        self._recorded_capture_path = None
        self.capture_progress.setValue(0)
        self.capture_status.setText("Re-checking saved captures…")
        self.capture_status.setToolTip("")

        def operation(progress, cancel):
            return recheck_all_captures(snapshot, workspace.directory, progress, cancel)

        def done(report):
            # Apply only QA fields; metadata edits during the scan survive.
            rows = {e.y_path: e for e in workspace.project.entries}
            previous = {}
            try:
                for entry in snapshot.entries:
                    if entry.status == "captured" and not entry.synthetic_mute:
                        target = rows.get(entry.y_path)
                        if target is not None and target.status == "captured":
                            previous[entry.y_path] = target.qa
                            target.qa = entry.qa
                save_project(workspace.project, workspace.directory)
            except Exception as error:
                for path, qa in previous.items():
                    rows[path].qa = qa
                self.notify_error(error)
                return
            if self.session is not None:
                self.session.project = workspace.project
            self._capture_recheck_report = report
            self.refresh_captures()

        self.run_audio(operation, done)

    def record(self):
        if not self.workspace or self.busy() or not self.rig_ready.isChecked():
            return
        row = self.capture_table.currentRow()
        if (0 <= row < len(self._capture_entries)
                and self._capture_entries[row].synthetic_mute):
            self.capture_status.setText(
                "This Mute capture is already complete; no physical recording is needed."
            )
            return
        references = (
            self.capture_level.level(),
            self.input_dbu.value() if self.input_calibration.isChecked() else None,
            self.output_dbu.value() if self.output_calibration.isChecked() else None,
        )
        historical = (
            self.workspace.project.capture_level_dbfs,
            self.workspace.project.input_level_dbu,
            self.workspace.project.output_level_dbu,
        )
        if references != historical:
            if self.apply_plan(for_capture=True):
                self.capture_status.setText(
                    "Capture settings updated. Confirm the rig before recording."
                )
            return
        index = self.capture_table.currentRow()
        if index < 0 or index >= len(self._capture_entries):
            return
        try:
            if not self.device.currentData():
                raise ValueError(
                    "Select an available audio interface in Project & routing."
                )
            audio = self.audio_settings()
            if audio.input_channel is None or audio.output_channel is None:
                raise ValueError(
                    "Select a Send output and Return input in Settings before capturing."
                )
            if self.workspace.project.capture_type == "parametric" and (
                not audio.loopback_enabled
                or audio.loopback_input_channel == audio.input_channel
                or audio.loopback_output_channel == audio.output_channel
            ):
                raise ValueError(
                    "Parametric captures require separate clean loopback input and output channels. Configure them in Settings."
                )
            problem = timebase_problem(self.workspace.project, self.workspace.directory)
            if problem:
                raise ValueError(problem)
            entry = self._capture_entries[index]
            static = self.workspace.project.capture_type == "static"
            group = (
                [
                    e
                    for e in self.workspace.project.entries
                    if e.capture_id == entry.capture_id
                ]
                if static
                else [entry]
            )
            from nam.capture.input_routes import simultaneous_entries
            if static:
                group = [e for e in self.workspace.project.entries if
                         (e.take_group and e.take_group == entry.take_group)
                         or (not entry.take_group and e.capture_id == entry.capture_id)]
            else:
                group = simultaneous_entries(self.workspace.project, entry)
            if static and self.workspace.project.static_validation_from_head:
                # The separate validation take is no longer needed. Preserve
                # any old validation WAVs, but never play/recapture them.
                group = [e for e in group if e.split == "train"]
            captures = sorted(group, key=lambda e: e.split != "train") if static else group
            if any(e.status == "captured" for e in captures):
                backup = (
                    self.workspace.directory
                    / "history"
                    / ("recapture-" + str(time.time_ns()))
                )
                for relative in (e.y_path for e in captures):
                    source = self.workspace.directory / relative
                    if not Path(relative).is_absolute() and source.exists():
                        target = backup / relative
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(source, target)
            self.remember_capture_calibration()
            session = self._get_session()
            self.capture_status.setText(
                "Recording… Timing is checked at the beginning and end of this recording."
            )
            self.capture_progress.setValue(0)
            self._recorded_control_values = dict(entry.params)
            self._recorded_capture_path = entry.y_path
            selected_passes = self.capture_passes.currentData()

            def capture_signals(progress, cancel):
                if static:
                    invalidated = any(e.status == "captured" for e in captures if e.split == "validation")
                    for validation in [e for e in captures if e.split == "validation"]:
                        validation.status = "pending"
                        validation.delay = validation.qa = validation.captured_at = validation.stream_config = None
                        validation.validation_from_tail = False
                    # Persist every invalidation before any Train take can succeed.
                    if invalidated:
                        save_project(session.project, session.project_dir)
                        update_data_json(session.project, session.project_dir)
                results = []
                for split in dict.fromkeys(e.split for e in captures):
                    batch = [e for e in captures if e.split == split]
                    passes = 1 if split == "gain" else selected_passes
                    self.capture_stage.emit(f"Recording {split} · {len(batch)} input(s) simultaneously · {passes} pass(es)")
                    if progress:
                        progress(0.0)
                    options = {"passes": passes} if passes != 1 else {}
                    if len(batch) > 1:
                        results.extend(session.capture_entries(batch, progress=progress, cancel=cancel, **options))
                    else:
                        results.append(session.capture_entry(batch[0], progress=progress, cancel=cancel, **options))
                    if progress:
                        progress(1.0)
                return results if static or len(results) > 1 else results[0]

            self.run_audio(capture_signals, self._capture_done)
            status_col = 1 if static else 2
            for col in range(self.capture_table.columnCount()):
                item = self.capture_table.item(index, col)
                if item is not None:
                    item.setForeground(QColor("#00ff00"))
                    if col == status_col:
                        item.setText("Running")
                        item.setToolTip("Running")
        except Exception as error:
            self.notify_error(error)

    def _capture_done(self, qa):
        QApplication.beep()
        if self.workspace and self.session:
            self.workspace.project = self.session.project
            last = next(
                (
                    e
                    for e in self.workspace.project.entries
                    if e.y_path == getattr(self, "_recorded_capture_path", None)
                ),
                None,
            )
            if last is not None and last.split == "gain":
                from nam.capture.output_gain import advance_calibration
                try:
                    advance_calibration(
                        self.workspace.project, self.workspace.directory
                    )
                    if (
                        self.workspace.project.output_gain_state.get("screen_decision")
                        == "warning"
                    ):
                        self.review_volume_check()
                except ValueError as error:
                    self.workspace.project.output_gain = None
                    self.workspace.project.output_gain_state.update(
                        status="failed", message=str(error)
                    )
                    self.notify_error(str(error))
                save_project(self.workspace.project, self.workspace.directory)
        self._last_recorded_params = dict(self._recorded_control_values)
        self.rig_ready.setChecked(False)
        reports = qa if isinstance(qa, list) else [qa]
        self.capture_progress.setValue(100)
        self.capture_status.setText(f"Saved {len(reports)} signal recording(s)")
        self.refresh_captures()
        row = self.capture_table.currentRow()
        if 0 <= row < len(self._capture_entries):
            following = self._capture_entries[row]
            if following.y_path != getattr(
                self, "_recorded_capture_path", following.y_path
            ):
                self.capture_progress.setValue(0)
        messages = [
            message for report in reports for message in report.messages
            if not message.endswith(VERIFIED_TIMESTAMP_NOTICE)
        ]
        if messages:
            QMessageBox.warning(self, "Capture quality check", "\n".join(messages))

    def _ask_volume_warning(self, message):
        box = QMessageBox(self)
        box.setWindowTitle("Clean volume verification")
        box.setIcon(QMessageBox.Icon.Warning)
        box.setText("Peak and RMS levels show a possible non-linear volume response.")
        box.setInformativeText(
            message
            + "\n\nCheck the audio interface or reamp box for distortion, or go back to Plan and remove Clean volume."
        )
        proceed = box.addButton("Dismiss", QMessageBox.ButtonRole.AcceptRole)
        back = box.addButton("Go back to Plan", QMessageBox.ButtonRole.ActionRole)
        box.setDefaultButton(proceed)
        box.exec()
        return (
            "dismiss"
            if box.clickedButton() is proceed
            else "plan" if box.clickedButton() is back else "dismiss"
        )

    def review_volume_check(self):
        if not self.workspace:
            return
        project = self.workspace.project
        state = project.output_gain_state
        if state.get("screen_decision") != "warning":
            return
        choice = self._ask_volume_warning(state.get("warning_message", ""))
        if choice == "dismiss":
            state["screen_decision"] = "accepted"
            from nam.capture.output_gain import advance_calibration

            advance_calibration(project, self.workspace.directory)
        elif choice == "plan":
            self.workspace.save()
            self.navigate(1)
            return
        self.workspace.save()
        self.refresh_captures()

    def cancel_capture(self):
        if hasattr(self, "capture_progress"):
            self.capture_progress.setValue(0)
        if self.cancel_token:
            self.cancel_token.cancel()

    def export_best_model(self):
        entry = self.queue_controller.store.get(self.selected_job_id) if self.selected_job_id else None
        if (
            not self.job
            or entry is None
            or len(self._selected_queue_ids()) > 1
            or getattr(self, "export_worker", None)
        ):
            return
        spec = read_json(self.job / "spec.json")
        extension = training.intermediate_export_extension(spec)
        if extension == ".pnam" and entry["state"] == "queued":
            progress = training.job_progress(self.job)
            member = min(progress.get("member", 0), max(0, spec.get("members", 1) - 1))
            from .fast_cpu_options import uses_native_training
            checkpoint = (self.job / f"member-{member}" / "model_parametric.pnam"
                          if uses_native_training(spec["preferences"]) else self.job / f"resume-{member}.ckpt")
            if not checkpoint.is_file():
                self.notify_error("No completed validation epoch is available to export yet.")
                return
        title = "Export best PNAM" if extension == ".pnam" else "Export best NAM"
        file_filter = (
            "Parametric NAM model (*.pnam)"
            if extension == ".pnam"
            else "NAM model (*.nam)"
        )
        from .model_names import model_basename

        name = spec.get("model", {}).get("metadata", {}).get("name")
        if spec.get("static_captures"):
            member = min(
                training.job_progress(self.job).get("member", 0),
                len(spec["static_captures"]) - 1,
            )
            name = spec["static_captures"][member]["name"]
        default = Path(
            spec.get("models_directory", str(Path(spec["project"]) / "models"))
        ) / (model_basename(name, "Model") + extension)
        filename, _ = self.choose_save_file(title, default, file_filter)
        if not filename:
            return
        if Path(filename).suffix.lower() != extension:
            filename = str(Path(filename).with_suffix(extension))
        atomic_write_json(
            self.job / "export-request.json",
            {"id": str(time.time_ns()), "path": filename},
        )
        if self.queue_controller.is_local_active(self.selected_job_id):
            self.export_status.setText(
                "Export requested; waiting for the next training batch boundary."
            )
        else:
            from .queue_controller import ExportSavedBest

            self.export_status.setText(
                "Exporting the best saved model…"
            )
            self.export_worker = ExportSavedBest(self.job, self)
            self.export_worker.finished.connect(self._saved_export_finished)
            self.export_worker.start()
        self.export_best_button.setEnabled(False)

    def _saved_export_finished(self):
        self.export_worker.deleteLater()
        self.export_worker = None
        self._play_model_options_loaded = False
        self.refresh_training()

    def _tick_queue_seconds(self):
        elapsed = self._elapsed_clock.value()
        self.metrics["elapsed"].setText(duration(elapsed))
        eta = getattr(self, "_queue_eta", None)
        delta = (
            time.monotonic() - getattr(self, "_queue_eta_started", time.monotonic())
            if self._elapsed_clock.running
            else 0
        )
        self.metrics["eta"].setText(
            duration(max(0, eta - delta) if eta is not None else None)
        )
        if self._elapsed_clock.running and self.isVisible():
            self.queue_seconds_timer.start(max(1, math.ceil((1 - elapsed % 1) * 1000)))
        else:
            self.queue_seconds_timer.stop()

    def _render_job_progress(self):
        progress = training.job_progress(self.job)
        spec = (
            read_json(self.job / "spec.json", {}, tolerate_corrupt=True)
            if self.job
            else {}
        )
        total_epochs = spec.get("preferences", {}).get("epochs")
        static_job = bool(spec.get("static_captures"))
        self.queue_metric_cards[2].setVisible(not static_job)
        member = self._selected_static_member()
        member_active = True
        if member is not None:
            entry = self.queue_controller.store.get(self.selected_job_id)
            if entry and member < len(spec.get("static_captures") or []):
                progress, _, member_active = self._static_member_progress(entry, spec, progress, member)
        if not progress:
            self._elapsed_clock.update(None, 0, False)
            self.queue_seconds_timer.stop()
            self.esr_chart.set_history([], total_epochs)
            entry = (
                self.queue_controller.store.get(self.selected_job_id)
                if self.selected_job_id
                else None
            )
            self.training_status.setText(
                (entry or {}).get("error")
                or "This training instance has no progress data yet."
            )
            for metric in self.metrics.values():
                metric.setText("—")
            self.train_progress.setValue(0)
            self.update_enabled()
            return
        from .a2_flavors import flavor_for
        history = progress.get("esr_history", [])
        if static_job:
            history = [{k: v for k, v in row.items() if k not in ("train_full", "train_lite")} for row in history]
        self.esr_chart.set_history(history, total_epochs, flavor_for(spec))
        status = progress.get("status", "starting")
        selected = (
            self.queue_controller.store.get(self.selected_job_id)
            if self.selected_job_id
            else None
        )
        queue_state = selected["state"] if selected and member is None else status
        if queue_state in (
            "queued",
            "paused",
            "stopped",
            "interrupted",
            "pausing",
            "stopping",
        ):
            status = queue_state
        message = progress.get("message", status.replace("_", " ").title())
        if queue_state == "queued":
            message = "Waiting in the training queue. This instance keeps its original settings and recordings."
        elif queue_state in ("paused", "stopped", "interrupted"):
            if selected and selected.get("device") not in ("kaggle", "colab", "colab_auto"):
                message = f"{queue_state.title()}. Resume belongs to this training instance, independently of the open project."
        elif queue_state in ("pausing", "stopping"):
            if selected and selected.get("device") not in ("kaggle", "colab", "colab_auto"):
                message = f"{queue_state.title()} at the next batch boundary. The last complete epoch is kept."
        if status == "failed" and progress.get("resume_available"):
            message += f"\nA checkpoint is available. Resume restarts epoch {progress.get('restart_epoch', 1)}."
        active = member_active and self.queue_controller.is_active(self.selected_job_id)
        if not active and status in (
            "running",
            "scoring",
            "starting",
        ):
            message = "Previous session interrupted. Resume from the last complete saved epoch."
        self.training_status.setText(
            f"Round {progress.get('round', 1)} · Model {min(progress.get('member', 0) + 1, progress.get('members', 1))} / {progress.get('members', 1)} · {message}"
            + (
                f"\n{progress['device_name']} · batch {progress.get('batch_size')} · {progress.get('train_batches')} batches per epoch"
                if progress.get("device_name")
                else ""
            )
        )
        epoch, epochs = progress.get("epoch", 0), progress.get("epochs", 1)
        self.metrics["epoch"].setText(f"{epoch} / {epochs}")
        esr = progress.get("best_esr")
        self.metrics["esr"].setText("—" if esr is None else f"{esr:.5f}")
        train_esr = progress.get("best_train_esr")
        self.metrics["train_esr"].setText(
            "—" if train_esr is None else f"{train_esr:.5f}"
        )
        speed_avg = progress.get("iterations_per_second")
        self.metrics["speed_avg"].setText(
            f"{speed_avg:.2f} it/s" if isinstance(speed_avg, (int, float))
            and math.isfinite(speed_avg) and speed_avg > 0 else "—"
        )
        running = (
            active and status in ("starting", "running", "scoring", "pausing", "stopping")
        )
        if member is None or member_active:
            self._elapsed_clock.update(str(self.job), progress.get("elapsed", 0), running,
                                       sample_time=progress.get("elapsed_sample_time"))
            self._queue_eta = progress.get("eta")
            self._queue_eta_started = time.monotonic()
            self._tick_queue_seconds()
        else:
            self._elapsed_clock.update(None, 0, False)
            self.queue_seconds_timer.stop()
            self.metrics["elapsed"].setText("—")
            self.metrics["eta"].setText("—")
        epoch_fraction = (max(0, epoch - 1) + progress.get("batch_fraction", 0)) / max(epochs, 1)
        fraction = (
            epoch_fraction if member is not None else
            (progress.get("member", 0) + epoch_fraction) / max(1, progress.get("members", 1))
        )
        self.train_progress.setValue(
            1000
            if status in ("completed", "needs_captures")
            else int(min(1, fraction) * 1000)
        )
        logfile = self.job / "worker.log"
        captures = spec.get("static_captures") or []
        legacy_name = captures[member].get("name") if member is not None and member < len(captures) else None
        if logfile.exists():
            from .training_log import TrainingLog
            fallback_label = (f"A2 Full + Lite: {legacy_name}" if legacy_name else
                              progress.get("training_label") or
                              ("SlimmableContainer" if static_job else "ParametricSlimmableContainer"))

            if (
                getattr(self, "_log_reader", None) is None
                or self._log_reader.path != logfile
                or self._log_reader.member != member
                or self._log_reader.legacy_name != legacy_name
                or self._log_reader.fallback_label != fallback_label
            ):
                self._log_reader = TrainingLog(logfile, member=member, legacy_name=legacy_name, fallback_label=fallback_label)
            content = self._log_reader.read()
            if member is not None and not content.strip():
                content = "No individual log recorded for this training yet."
            if content != self._log_content:
                scrollbar = self.details.verticalScrollBar()
                position = scrollbar.value()
                follow = position >= scrollbar.maximum() - 2
                horizontal = self.details.horizontalScrollBar().value()
                self.details.setPlainText(content)
                if follow:
                    self.details.moveCursor(QTextCursor.MoveOperation.End)
                else:
                    scrollbar.setValue(position)
                self.details.horizontalScrollBar().setValue(horizontal)
                self._log_content = content
        result = read_json(self.job / "export-result.json", {})
        request = read_json(self.job / "export-request.json", {})
        if result and result.get("id") == request.get("id"):
            self.export_status.setText(
                f"Exported: {result['path']}"
                if result.get("ok")
                else f"Export failed: {result.get('error', 'Unknown error')}"
            )
        self.update_enabled()

