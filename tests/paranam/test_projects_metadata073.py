"""Draft 0.7.3 project safety and editable model metadata regression tests."""

import json
from pathlib import Path

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMessageBox

from paranam import wizard


class FakeCheckBox:
    def __init__(self, *args):
        self._checked = False

    def isChecked(self):
        return self._checked

    def setChecked(self, checked):
        self._checked = checked


def test_project_delete_requires_confirmation_and_defaults_to_keep_files(
    window, workspace, monkeypatch
):
    window.settings.setValue("recent", [str(workspace.directory)])
    window._refresh_recent()
    window.recent.setCurrentRow(0)
    assert window.delete_project_button.isEnabled()

    class Confirmation:
        Icon = QMessageBox.Icon
        ButtonRole = QMessageBox.ButtonRole
        StandardButton = QMessageBox.StandardButton
        confirm = False
        delete_directory = False
        dialogs = []

        def __init__(self, parent=None):
            self.checkbox = None
            self.delete = object()
            self.cancel = object()
            self.clicked = None
            self.dialogs.append(self)

        def setIcon(self, value):
            pass

        def setWindowTitle(self, value):
            pass

        def setText(self, value):
            pass

        def setInformativeText(self, value):
            pass

        def setCheckBox(self, checkbox):
            self.checkbox = checkbox

        def addButton(self, *args):
            return self.delete if args[0] == "Delete" else self.cancel

        def setDefaultButton(self, *args):
            pass

        def exec(self):
            assert self.checkbox is not None
            assert not self.checkbox.isChecked()
            self.checkbox.setChecked(self.delete_directory)
            self.clicked = self.delete if self.confirm else self.cancel

        def clickedButton(self):
            return self.clicked

    monkeypatch.setattr(wizard, "QMessageBox", Confirmation)
    monkeypatch.setattr(wizard, "QCheckBox", FakeCheckBox)
    window.delete_selected_project()
    assert workspace.directory.is_dir()  # Cancel does nothing.
    assert str(workspace.directory) in window.settings.value("recent", [])

    Confirmation.confirm = True
    window.delete_selected_project()
    assert workspace.directory.is_dir()  # Default Delete only removes the entry.
    assert str(workspace.directory) not in window.settings.value("recent", [])
    assert len(Confirmation.dialogs) == 2


def test_recent_project_stays_listed_when_access_is_denied(window, workspace, monkeypatch):
    window.settings.setValue("recent", [str(workspace.directory)])

    def read_denied(*args, **kwargs):
        raise PermissionError("Access to Downloads denied")

    monkeypatch.setattr(wizard, "read_json", read_denied)
    window._refresh_recent()
    assert window.recent.count() == 1
    assert window.recent.item(0).data(Qt.ItemDataRole.UserRole) == str(workspace.directory)


@pytest.mark.parametrize("manifest_state", ["present", "missing", "access_denied"])
def test_project_delete_explicit_opt_in_removes_directory(
    window, workspace, monkeypatch, manifest_state
):
    window.settings.setValue("recent", [str(workspace.directory)])
    window._refresh_recent()
    window.recent.setCurrentRow(0)

    class Confirmation:
        Icon = QMessageBox.Icon
        ButtonRole = QMessageBox.ButtonRole
        StandardButton = QMessageBox.StandardButton

        def __init__(self, parent=None):
            self.selected = object()

        def setIcon(self, *args):
            pass

        def setWindowTitle(self, *args):
            pass

        def setText(self, *args):
            pass

        def setInformativeText(self, *args):
            pass

        def setCheckBox(self, checkbox):
            assert not checkbox.isChecked()
            checkbox.setChecked(True)

        def addButton(self, *args):
            return self.selected if args[0] == "Delete" else object()

        def setDefaultButton(self, *args):
            pass

        def exec(self):
            pass

        def clickedButton(self):
            return self.selected

    monkeypatch.setattr(wizard, "QMessageBox", Confirmation)
    monkeypatch.setattr(wizard, "QCheckBox", FakeCheckBox)
    errors = []
    monkeypatch.setattr(window, "notify_error", errors.append)
    manifest = workspace.directory / "capture_project.json"
    if manifest_state == "missing":
        manifest.unlink()
    if manifest_state == "access_denied":
        real_lstat = Path.lstat

        def check_access(path):
            if path == manifest:
                raise PermissionError("Access to Downloads denied")
            return real_lstat(path)

        monkeypatch.setattr(Path, "lstat", check_access)

    window.delete_selected_project()
    if manifest_state == "present":
        assert not errors
        assert not workspace.directory.exists()
        assert not window.settings.value("recent", [])
    else:
        assert workspace.directory.is_dir()
        assert str(workspace.directory) in window.settings.value("recent", [])
        expected = {
            "missing": "capture_project.json is missing",
            "access_denied": "Access to Downloads denied",
        }
        assert len(errors) == 1
        assert expected[manifest_state] in errors[0]


def test_model_dbu_fields_only_change_export_metadata(window, workspace):
    window._attach(workspace)
    window.input_calibration.setChecked(True)
    window.output_calibration.setChecked(True)
    window.input_dbu.setValue(12.5)
    window.output_dbu.setValue(18.25)
    # A newly opened project receives values from the active Settings.
    window._attach(workspace)
    fields = window.metadata_editor.fields
    assert float(fields["input_level_dbu"].text()) == 12.5
    assert float(fields["output_level_dbu"].text()) == 18.25
    assert fields["input_z"].placeholderText() == ""
    fields["input_level_dbu"].setText("-4,5")
    fields["output_level_dbu"].setText("2.75")
    window.metadata_editor.emit_metadata()
    assert workspace.project.user_metadata["input_level_dbu"] == -4.5
    assert workspace.project.user_metadata["output_level_dbu"] == 2.75
    assert window.input_dbu.value() == 12.5
    assert window.output_dbu.value() == 18.25


def test_existing_project_dbu_defaults_to_historical_calibration(window, workspace):
    from nam.capture.export import build_hyper_a2_model_config

    window._attach(workspace)
    window.input_calibration.setChecked(True)
    window.output_calibration.setChecked(True)
    window.input_dbu.setValue(12.5)
    window.output_dbu.setValue(18.25)
    workspace.project.input_level_dbu = 10
    workspace.project.output_level_dbu = 16
    workspace.project.user_metadata = {}
    workspace.save()
    window._attach(workspace)
    fields = window.metadata_editor.fields
    assert float(fields["input_level_dbu"].text()) == 10
    assert float(fields["output_level_dbu"].text()) == 16
    fields["input_level_dbu"].setText("8")
    fields["output_level_dbu"].setText("14")
    window.metadata_editor.emit_metadata()
    metadata = build_hyper_a2_model_config(workspace.project)["metadata"]
    assert metadata["input_level_dbu"] == 8
    assert metadata["output_level_dbu"] == 14
    assert workspace.project.input_level_dbu == 10
    assert workspace.project.output_level_dbu == 16
    assert window.input_dbu.value() == 12.5
    assert window.output_dbu.value() == 18.25
