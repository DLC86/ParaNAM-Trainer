"""Select named interface returns for a static take."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QDialog, QDialogButtonBox, QLabel, QLineEdit, QMessageBox, QTableWidget, QTableWidgetItem, QVBoxLayout

class CaptureInputsDialog(QDialog):
    def __init__(self, parent, channels, sources, *, select=True):
        super().__init__(parent)
        self.setWindowTitle("Capture inputs")
        self.resize(860, 380)
        self._sources = sources
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Select inputs for this take. Each selected input creates a separate model."))
        layout.addWidget(QLabel("Return levels are configured in Settings. Uncalibrated secondary returns omit output calibration metadata."))
        self.table = QTableWidget(len(sources), 4)
        self.table.setHorizontalHeaderLabels(["Use", "Input", "Name suffix", "Return level at 0 dBFS"])
        self.table.setColumnWidth(0, 45)
        self.table.setColumnWidth(1, 180)
        self.table.setColumnWidth(2, 160)
        self.table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.table)
        for row, source in enumerate(sources):
            item = QTableWidgetItem()
            item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if source.get("selected", True) else Qt.CheckState.Unchecked)
            self.table.setItem(row, 0, item)
            combo = QComboBox()
            combo.addItem(f"Input {source['channel']}", source["channel"])
            combo.setEnabled(False)
            self.table.setCellWidget(row, 1, combo)
            self.table.setCellWidget(row, 2, QLineEdit(source["name"]))
            reference = source.get("output_level_dbu")
            if source["channel"] == parent.input_channel.currentData():
                reference = parent.output_dbu.value() if parent.output_calibration.isChecked() else None
            item = QTableWidgetItem(f"{reference:g} dBu" if reference is not None else "Unset")
            item.setFlags(Qt.ItemFlag.ItemIsEnabled)
            self.table.setItem(row, 3, item)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def accept(self):
        values = [dict(source, name=self.table.cellWidget(row, 2).text().strip())
                  for row, source in enumerate(self._sources)
                  if self.table.item(row, 0).checkState() == Qt.CheckState.Checked]
        if not values or any(not v["name"] for v in values) or len({v["name"].casefold() for v in values}) != len(values):
            QMessageBox.warning(self, "Capture inputs", "Select at least one input and use distinct nonempty names.")
            return
        self.sources = values
        super().accept()

def input_sources(window):
    primary = window.input_channel.currentData()
    sources = [s for s in getattr(window, "_capture_inputs", []) if s.get("channel") is not None and s["channel"] != primary]
    if primary is not None:
        sources.insert(0, {"channel": primary, "name": "Return 1 (Main)"})
    return sources

def interface_channels(window):
    return [(window.input_channel.itemData(i), window.input_channel.itemText(i))
            for i in range(window.input_channel.count()) if window.input_channel.itemData(i) is not None]
