"""Personal presets of Advanced training settings, shared across projects."""

import copy
import json

from PySide6.QtCore import QSignalBlocker
from PySide6.QtWidgets import QComboBox, QDoubleSpinBox, QHBoxLayout, QInputDialog, QPushButton


class TrainingPresets:
    def build_training_presets(self, form):
        self.saved_training_preset = QComboBox()
        self.saved_training_preset.setMinimumWidth(180)
        self.saved_training_preset.activated.connect(self.load_saved_training_preset)
        row = QHBoxLayout()
        row.addWidget(self.saved_training_preset, 1)
        save = QPushButton("Save as…")
        save.setFixedSize(105, 36)
        self.save_training_preset_button = save
        save.clicked.connect(self.save_training_preset)
        row.addWidget(save)
        self.delete_training_preset_button = QPushButton("Delete")
        self.delete_training_preset_button.setFixedSize(90, 36)
        self.delete_training_preset_button.clicked.connect(self.delete_training_preset)
        row.addWidget(self.delete_training_preset_button)
        form.insertRow(0, "Training preset", row)
        self.refresh_training_presets()

    def training_presets(self):
        try:
            data = json.loads(self.settings.value("training_presets_v1", "{}"))
            return data if isinstance(data, dict) else {}
        except (ValueError, TypeError):
            return {}

    def _preset_options(self, kind, options, batch_size):
        """Compare normalized, editable values at the actual widget precision.

        A copied workspace prevents comparison with Default/legacy presets from
        changing the real project's preferences or training configuration.
        """
        from .cadences import editable_cadences

        workspace = copy.copy(self.workspace)
        workspace.preferences = dict(self.workspace.preferences)
        workspace.preferences["capture_type"] = kind
        workspace.preferences["advanced_" + kind] = dict(options)
        workspace.preferences["static_batch_size" if kind == "static" else "batch_size"] = batch_size
        values = editable_cadences(workspace, workspace.training_options(kind))
        result = {}
        for key, field in self.advanced_fields.items():
            value = values.get(key, 1) if key.endswith("_decay_factor") else values[key]
            if isinstance(field, QDoubleSpinBox):
                value = round(float(value), field.decimals())
            result[key] = value
        return batch_size, result

    def _matching_training_preset(self, kind, preferred=None, recipes=None):
        from .workspace import new_project_training_defaults

        workspace = self.workspace
        batch_key = "static_batch_size" if kind == "static" else "batch_size"
        batch = workspace.preferences[batch_key]
        actual = self._preset_options(kind, workspace.training_options(kind), batch)
        default_batch, default_options = new_project_training_defaults(kind)
        default = self._preset_options(kind, default_options, default_batch)
        recipes = self.training_presets() if recipes is None else recipes
        names = sorted(recipes, key=str.casefold)
        if isinstance(preferred, str) and preferred in names:
            names.remove(preferred)
            names.insert(0, preferred)
        for name in names:
            recipe = recipes[name]
            if not isinstance(recipe, dict) or recipe.get("capture_type") != kind:
                continue
            try:
                match = self._preset_options(kind, recipe["options"], recipe["batch_size"])
            except (KeyError, TypeError, ValueError, OSError, RuntimeError):
                continue
            if actual == match and (actual != default or name == preferred):
                return name
        return None if actual == default else False

    def refresh_training_presets(self, selected=None, *, kind=None):
        field = self.saved_training_preset
        kind = kind or (self.workspace.preferences["capture_type"] if self.workspace else "parametric")
        recipes = self.training_presets()
        previous = field.currentData() if selected is None else selected
        match = self._matching_training_preset(kind, previous, recipes) if self.workspace else None
        with QSignalBlocker(field):
            field.clear()
            field.addItem("Default", None)
            for name, recipe in sorted(recipes.items(), key=lambda p: p[0].casefold()):
                if isinstance(recipe, dict) and recipe.get("capture_type") == kind:
                    field.addItem(name, name)
            if match is False:
                field.addItem("(not saved)", False)
                field.model().item(field.count() - 1).setEnabled(False)
                field.setCurrentIndex(field.count() - 1)
            else:
                field.setCurrentIndex(0 if match is None else field.findData(match))
        self.delete_training_preset_button.setEnabled(isinstance(match, str))

    def save_training_preset(self):
        if not self.workspace or self.busy():
            return
        name, accepted = QInputDialog.getText(self, "Save training preset", "Preset name:")
        if not accepted or not name.strip():
            return
        name = name.strip()
        if name.casefold() in ("default", "(not saved)"):
            self.notify_error("This preset name is reserved.")
            return
        self.save_preferences()
        recipes = self.training_presets()
        recipes[name] = dict(
            capture_type=self.workspace.preferences["capture_type"],
            batch_size=self.batch_size.value(),
            options=copy.deepcopy(self.workspace.training_options()),
        )
        self.settings.setValue("training_presets_v1", json.dumps(recipes, allow_nan=False))
        self.refresh_training_presets(name)

    def load_saved_training_preset(self, *_):
        if not self.workspace or self.busy():
            return
        name = self.saved_training_preset.currentData()
        if name is None:
            self.reset_advanced_options()
            return
        if name is False:
            return
        recipe = self.training_presets().get(name)
        kind = self.workspace.preferences["capture_type"]
        if not recipe or recipe.get("capture_type") != kind:
            return
        prefs = self.workspace.preferences
        # Older recipes contain epochs. Deliberately ignore all non-advanced
        # fields, including any training device saved by an earlier version.
        prefs["advanced_" + kind] = copy.deepcopy(recipe["options"])
        prefs["static_batch_size" if kind == "static" else "batch_size"] = recipe["batch_size"]
        with QSignalBlocker(self.batch_size):
            self.batch_size.setValue(recipe["batch_size"])
        self.load_advanced_options(kind)
        self.save_preferences()
        self.refresh_training_presets(name)

    def delete_training_preset(self):
        name = self.saved_training_preset.currentData()
        if not isinstance(name, str):
            return
        recipes = self.training_presets()
        recipes.pop(name, None)
        self.settings.setValue("training_presets_v1", json.dumps(recipes))
        self.refresh_training_presets()
