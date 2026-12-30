"""Advanced-options editor generated from Bolt's module catalog, not a fixed list."""
from __future__ import annotations

from copy import deepcopy
from decimal import Decimal
import json

from PySide6.QtCore import QProcess, QProcessEnvironment, QTimer, Signal, Qt
from PySide6.QtWidgets import QCheckBox, QFormLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from . import bolt_training
from .bolt_module_options import parse_catalog, validate_choices
from .numeric import DecimalSpinBox


class BoltModuleOptions(QWidget):
    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._catalog = {}
        self._choices = {}
        self._static = False
        self._problem = ""
        self._loaded_program = None
        self._query_program = None
        self._queried = False
        self._process = QProcess(self)
        self._process.finished.connect(self._finished)
        self._process.errorOccurred.connect(self._process_error)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._timeout)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.status = QLabel("Optional Bolt loss modules. Enable only the ones you want to use.")
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.refresh_button = QPushButton("Refresh Bolt modules")
        self.refresh_button.clicked.connect(self.refresh)
        layout.addWidget(self.status)
        layout.addWidget(self.refresh_button)
        self._rows = QWidget()
        self.form = QFormLayout(self._rows)
        self.form.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._rows)
        self.checkboxes = {}
        self.fields = {}

    def load(self, choices, *, static):
        self._choices = deepcopy(choices)
        self._static = static
        self._render()

    def choices(self):
        return deepcopy(self._choices)

    def set_catalog(self, payload):
        self._catalog = parse_catalog(payload)
        self._problem = ""
        self._render()

    def ensure_catalog(self, expanded):
        if expanded and (not self._queried or bolt_training.program() != self._loaded_program):
            self.refresh()

    def refresh(self):
        if self._process.state() != QProcess.ProcessState.NotRunning:
            return
        program = bolt_training.program()
        self._query_program = program
        self._queried = True
        if program is None:
            self._loaded_program = None
            self._catalog = {}
            self._problem = "Bolt is not installed. Saved module selections are preserved."
            self._render()
            return
        self._problem = ""
        # A refreshed executable may expose a different schema. Never discard saved choices.
        env = QProcessEnvironment()
        for key, value in bolt_training._environment().items():
            env.insert(key, value)
        self._process.setProcessEnvironment(env)
        self._process.setProgram(str(program))
        self._process.setArguments(["help", "modules", "--json"])
        self.refresh_button.setEnabled(False)
        self.status.setText("Reading module catalog from Bolt…")
        self._timer.start(8000)
        self._process.start()

    def _timeout(self):
        self._problem = "Bolt module catalog timed out. Saved selections are preserved."
        self._process.kill()

    def _process_error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self._timer.stop()
            self.refresh_button.setEnabled(True)
            self._catalog = {}
            self._problem = "Could not start Bolt to read its module catalog."
            self._render()

    def _finished(self, code, _status):
        self._timer.stop()
        self.refresh_button.setEnabled(True)
        try:
            if code != 0:
                reason = bytes(self._process.readAllStandardError()).decode("utf-8", errors="replace").strip()
                raise ValueError(reason or self._problem or "Bolt does not provide a module catalog")
            self.set_catalog(json.loads(bytes(self._process.readAllStandardOutput())))
            self._loaded_program = self._query_program
        except (ValueError, UnicodeError) as error:
            self._catalog = {}
            self._problem = str(error) + ". Saved selections are preserved."
            self._render()

    def _render(self):
        while self.form.rowCount():
            self.form.removeRow(0)
        self.checkboxes = {}
        self.fields = {}
        try:
            choices = validate_choices(self._choices)
        except ValueError as error:
            self.status.setText(str(error) + ". Reset advanced settings to clear the invalid selection.")
            return
        status = self._problem or "Optional Bolt loss modules. Enable only the ones you want to use."
        self.status.setText(status)
        # Model-specific modules are selected by the frozen architecture, not
        # as optional loss terms. Bolt catalog v1 may lack an architecture field.
        structural = {"paranam_module_probe", "film", "trainable_ir"}
        available = {name: m for name, m in self._catalog.items()
                     if name not in structural and not m.get("architecture")
                     and (not self._static or m["static"])}
        for name in sorted(available.keys() | choices.keys()):
            module = available.get(name)
            saved = choices.get(name, {})
            valid = module is not None
            if valid:
                declared = {o["name"]: o for o in module["options"]}
                valid = all(key in declared and declared[key]["min"] <= value <= declared[key]["max"]
                            for key, value in saved.items())
            checkbox = QCheckBox(module["title"] if module else name)
            checkbox.setObjectName("bolt-module-" + name)
            checkbox.setChecked(name in choices)
            self.checkboxes[name] = checkbox
            if not valid:
                checkbox.setText(checkbox.text() + " (unavailable or changed)")
                checkbox.setToolTip("Saved settings are retained. Uncheck to remove them explicitly.")
                self.form.addRow(checkbox)
                checkbox.toggled.connect(lambda checked, n=name:
                                         self._toggle(n, checked, None))
                continue
            hint = module["about"]
            if module["replaces_waveform"]:
                hint += " Requires MSE waveform loss; only one replacement module is allowed."
            checkbox.setToolTip(hint)
            self.form.addRow(checkbox)
            fields = {}
            for option in module["options"]:
                key = option["name"]
                value = saved.get(key, option["default"])
                field = DecimalSpinBox()
                decimals = max(6, *(-Decimal(str(v)).as_tuple().exponent for v in
                                      (option["min"], option["max"], option["default"], value)))
                field.setDecimals(min(decimals, 323))
                field.setRange(option["min"], option["max"])
                field.setValue(value)
                field.setKeyboardTracking(False)
                field.setToolTip(option["about"])
                if option["unit"]:
                    field.setSuffix(" " + option["unit"])
                field.setEnabled(checkbox.isChecked())
                field.setObjectName(f"bolt-module-{name}-{key}")
                fields[key] = field
                self.fields[name, key] = field
                self.form.addRow(key.replace("_", " ").capitalize(), field)
                field.valueChanged.connect(lambda value, n=name, k=key: self._edit(n, k, value))
            checkbox.toggled.connect(lambda checked, n=name, fs=fields:
                                     self._toggle(n, checked, fs))

    def _toggle(self, name, checked, fields):
        if fields is None:
            # Unknown or incompatible selections may only be removed.
            if not checked:
                self._choices.pop(name, None)
                self.checkboxes[name].setEnabled(False)
        elif checked:
            self._choices[name] = {key: field.value() for key, field in fields.items()}
        else:
            self._choices.pop(name, None)
        for field in (fields or {}).values():
            field.setEnabled(checked)
        self.changed.emit()

    def _edit(self, name, key, value):
        if name in self._choices:
            self._choices[name][key] = value
            self.changed.emit()
