"""Personal training recipes shared by all projects on this computer."""

import copy
import json

from PySide6.QtCore import QSignalBlocker
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QInputDialog, QPushButton

def button(text, callback):
    widget = QPushButton(text)
    widget.clicked.connect(callback)
    return widget


class TrainingPresets:
    def build_training_presets(self, form):
        self.saved_training_preset = QComboBox()
        self.saved_training_preset.setMinimumWidth(180)
        self.saved_training_preset.activated.connect(self.load_saved_training_preset)
        row = QHBoxLayout()
        row.addWidget(self.saved_training_preset, 1)
        row.addWidget(button("Save as…", self.save_training_preset))
        row.addWidget(button("Delete", self.delete_training_preset))
        form.addRow("Saved training preset", row)
        self.refresh_training_presets()

    def training_presets(self):
        try:
            data = json.loads(self.settings.value("training_presets_v1", "{}"))
            return data if isinstance(data, dict) else {}
        except (ValueError, TypeError):
            return {}

    def refresh_training_presets(self, selected=None, *, kind=None):
        field = self.saved_training_preset
        kind = kind or (self.workspace.preferences["capture_type"] if self.workspace else "parametric")
        with QSignalBlocker(field):
            field.clear()
            field.addItem("Current settings", None)
            for name, recipe in sorted(self.training_presets().items(), key=lambda p: p[0].casefold()):
                if isinstance(recipe, dict) and recipe.get("capture_type") == kind:
                    field.addItem(name, name)
            field.setCurrentIndex(max(0, field.findData(selected)))

    def save_training_preset(self):
        if not self.workspace or self.busy():
            return
        name, accepted = QInputDialog.getText(self, "Save training preset", "Preset name:")
        if not accepted or not name.strip():
            return
        name = name.strip()
        self.save_preferences()
        recipes = self.training_presets()
        recipes[name] = dict(
            capture_type=self.workspace.preferences["capture_type"],
            epochs=self.epochs.value(),
            batch_size=self.batch_size.value(),
            options=copy.deepcopy(self.workspace.training_options()),
        )
        self.settings.setValue("training_presets_v1", json.dumps(recipes, allow_nan=False))
        self.refresh_training_presets(name)

    def load_saved_training_preset(self, *_):
        if not self.workspace or self.busy():
            return
        name = self.saved_training_preset.currentData()
        recipe = self.training_presets().get(name)
        kind = self.workspace.preferences["capture_type"]
        if not recipe or recipe.get("capture_type") != kind:
            return
        prefs = self.workspace.preferences
        prefs["advanced_" + kind] = copy.deepcopy(recipe["options"])
        prefs["static_batch_size" if kind == "static" else "batch_size"] = recipe["batch_size"]
        prefs["epochs"] = prefs[kind + "_epochs"] = recipe["epochs"]
        with QSignalBlocker(self.epochs), QSignalBlocker(self.batch_size):
            self.epochs.setValue(recipe["epochs"])
            self.batch_size.setValue(recipe["batch_size"])
        self.load_advanced_options(kind)
        self.save_preferences()
        self.refresh_training_presets(name)

    def delete_training_preset(self):
        name = self.saved_training_preset.currentData()
        if name is None:
            return
        recipes = self.training_presets()
        recipes.pop(name, None)
        self.settings.setValue("training_presets_v1", json.dumps(recipes))
        self.refresh_training_presets()
