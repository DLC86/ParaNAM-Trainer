"""Editors for named interface returns and virtual switch input assignments."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QLineEdit,
    QMessageBox, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout,
)


class CaptureInputsDialog(QDialog):
    def __init__(self, parent, channels, sources, *, select=False):
        super().__init__(parent)
        self.setWindowTitle("Capture inputs")
        self.resize(570, 350)
        self.channels = list(channels)
        self.select = select
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(
            "Select inputs for this take. Each selected input creates a separate model."
            if select else "Name the return inputs on this interface (for example Direct, SM57, Ribbon)."
        ))
        self.table = QTableWidget(0, 3 if select else 2)
        self.table.setHorizontalHeaderLabels(["Use", "Input", "Name suffix"] if select else ["Input", "Name"])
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

    def accept(self):
        values = []
        offset = int(self.select)
        for row in range(self.table.rowCount()):
            if self.select and self.table.item(row, 0).checkState() != Qt.CheckState.Checked:
                continue
            values.append({"channel": self.table.cellWidget(row, offset).currentData(),
                           "name": self.table.cellWidget(row, offset + 1).text().strip()})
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
