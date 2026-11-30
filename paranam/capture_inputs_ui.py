"""Editors for named and calibrated interface returns."""

import math

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QLineEdit,
    QMessageBox, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)


class ReturnCalibrationField(QWidget):
    def __init__(self, parent, channel_combo, value, *, readonly=False):
        super().__init__()
        self.channel_combo = channel_combo
        self.window = parent
        self.value = QLineEdit("" if value is None else f"{value:g}")
        self.value.setPlaceholderText("Same as primary")
        self.value.setAccessibleName("Return calibration at 0 dBFS in dBu; blank uses the model type default")
        self.value.setToolTip("Blank inherits primary for parametric models; static secondary models omit output calibration metadata.")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.value)
        self.calibrate = QPushButton("Calibrate…")
        self.calibrate.clicked.connect(self.measure)
        layout.addWidget(self.calibrate)
        self.readonly = readonly
        channel_combo.currentIndexChanged.connect(self.update_channel)
        self.update_channel()

    def update_channel(self):
        primary = self.channel_combo.currentData() == self.window.input_channel.currentData()
        self.value.setReadOnly(self.readonly or primary)
        self.value.setPlaceholderText("Primary return calibration" if primary else
                                      "No output calibration" if self.readonly else
                                      "Primary (parametric) / unset (static)")
        self.calibrate.setVisible(not self.readonly and not primary)

    def measure(self):
        self.window.calibrate_levels(
            return_channel=self.channel_combo.currentData(),
            return_callback=lambda value: self.value.setText(f"{value:.3f}"),
        )

    def reference(self):
        if self.channel_combo.currentData() == self.window.input_channel.currentData():
            return None
        text = self.value.text().strip()
        if not text:
            return None
        value = float(text.replace(",", "."))
        if not math.isfinite(value) or not -200 <= value <= 200:
            raise ValueError("Enter a finite return calibration between -200 and 200 dBu")
        return value


class CaptureInputsDialog(QDialog):
    def __init__(self, parent, channels, sources, *, select=False):
        super().__init__(parent)
        self.setWindowTitle("Capture inputs")
        self.resize(860, 380)
        self.channels = list(channels)
        self.select = select
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(
            "Select inputs for this take. Each selected input creates a separate model."
            if select else "Name the return inputs on this interface (for example Direct, SM57, Ribbon)."
        ))
        hint = QLabel("Return calibration is dBu at 0 dBFS. Blank secondary values inherit primary for parametric models; static models leave the metadata unset.")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.table = QTableWidget(0, 4 if select else 3)
        self.table.setHorizontalHeaderLabels(["Use", "Input", "Name suffix", "Return calibration (dBu)"] if select else ["Input", "Name", "Return calibration (dBu)"])
        if select:
            self.table.setColumnWidth(0, 45)
        self.table.setColumnWidth(int(select), 180)
        self.table.setColumnWidth(int(select) + 1, 160)
        self.table.verticalHeader().setDefaultSectionSize(44)
        self.table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.table)
        for source in sources:
            self.add_row(source)
        if not select:
            row = QHBoxLayout()
            add = QPushButton("Add input")
            add.clicked.connect(lambda: self.add_row({}))
            remove = QPushButton("Remove input")
            remove.clicked.connect(lambda: self.table.removeRow(self.table.currentRow()))
            row.addWidget(add)
            row.addWidget(remove)
            layout.addLayout(row)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def add_row(self, source):
        row = self.table.rowCount()
        self.table.insertRow(row)
        offset = int(self.select)
        if self.select:
            item = QTableWidgetItem()
            item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if source.get("selected", True) else Qt.CheckState.Unchecked)
            self.table.setItem(row, 0, item)
        combo = QComboBox()
        for channel, name in self.channels:
            combo.addItem(f"{channel}: {name}", channel)
        wanted = source.get("channel")
        if wanted is None:
            used = {self.table.cellWidget(i, offset).currentData() for i in range(row)}
            wanted = next((c for c, _ in self.channels if c not in used), None)
        index = combo.findData(wanted)
        if index < 0 and wanted is not None:
            combo.addItem(f"{wanted}: unavailable", wanted)
            index = combo.count() - 1
        combo.setCurrentIndex(index)
        combo.setEnabled(not self.select)
        self.table.setCellWidget(row, offset, combo)
        self.table.setCellWidget(row, offset + 1, QLineEdit(source.get("name", f"Input {wanted or row + 1}")))
        self.table.setCellWidget(row, offset + 2, ReturnCalibrationField(
            self.parent(), combo, source.get("output_level_dbu"), readonly=self.select))

    def accept(self):
        values = []
        offset = int(self.select)
        for row in range(self.table.rowCount()):
            if self.select and self.table.item(row, 0).checkState() != Qt.CheckState.Checked:
                continue
            try:
                reference = self.table.cellWidget(row, offset + 2).reference()
            except ValueError:
                QMessageBox.warning(self, "Return calibration", "Enter a finite calibration in dBu, or leave the field blank to inherit the primary.")
                return
            values.append({"channel": self.table.cellWidget(row, offset).currentData(),
                           "name": self.table.cellWidget(row, offset + 1).text().strip(),
                           "output_level_dbu": reference})
        if (self.select and not values) or any(v["channel"] is None or not v["name"] for v in values):
            QMessageBox.warning(self, "Capture inputs", "Choose an input and a name for each row.")
            return
        if (len({v["channel"] for v in values}) != len(values)
                or len({v["name"].casefold() for v in values}) != len(values)):
            QMessageBox.warning(self, "Capture inputs", "Use distinct channels and names.")
            return
        self.sources = values
        super().accept()


def input_sources(window):
    sources = list(getattr(window, "_capture_inputs", []))
    channel = window.input_channel.currentData()
    if channel is not None and not any(s["channel"] == channel for s in sources):
        sources.insert(0, {"channel": channel, "name": "Return"})
    return sources


def interface_channels(window):
    return [(window.input_channel.itemData(i), window.input_channel.itemText(i))
            for i in range(window.input_channel.count()) if window.input_channel.itemData(i) is not None]
