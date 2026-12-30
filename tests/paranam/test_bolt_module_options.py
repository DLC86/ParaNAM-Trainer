import json
import os
import subprocess

import pytest

from paranam import bolt_training, training
from paranam.bolt_module_options import module_problem, parse_catalog, validate_choices
from paranam.fast_cpu_training import read, save
from paranam.workspace import Workspace
from tests.paranam.test_advanced_training import ready
from tests.paranam.test_bolt_training import make_job


def catalog(name="new_loss", static=False):
    return {"version": 1, "modules": [{"name": name, "title": "New loss",
            "about": "A runtime-discovered term", "static": static, "replaces_waveform": False,
            "options": [{"name": "weight", "min": 0, "max": 2, "default": .25, "unit": "",
                         "about": "Loss weight"}]}]}


def test_catalog_is_versioned_and_numeric_choices_are_not_silently_removed():
    assert parse_catalog(catalog())["new_loss"]["options"][0]["default"] == .25
    with pytest.raises(ValueError, match="catalog"):
        parse_catalog({"version": 2, "modules": []})
    with pytest.raises(ValueError, match="numeric"):
        validate_choices({"new_loss": {"weight": True}})
    assert validate_choices({"future_module": {}}) == {"future_module": {}}
    assert module_problem({"rms_level": {"weight": .1}}, "dual_file_esr_level")
    assert module_problem({"rms_level": {"weight": .1}}, "mse") is None


def test_new_module_fields_save_to_project_and_frozen_job(window, workspace):
    workspace.generate_plan()
    ready(workspace)
    window._attach(workspace)
    panel = window.bolt_module_options
    panel.set_catalog(catalog())
    assert panel.choices() == {}
    baseline = workspace.fingerprint()
    panel.checkboxes["new_loss"].setChecked(True)
    field = panel.fields["new_loss", "weight"]
    assert field.minimum() == 0 and field.maximum() == 2 and field.value() == .25
    field.setValue(.125)
    saved = Workspace(workspace.directory)
    assert saved.preferences["advanced_parametric"]["bolt_modules"] == {"new_loss": {"weight": .125}}
    assert saved.fingerprint() != baseline
    job = training.make_job(saved)
    spec = read(job / "spec.json")
    assert spec["learning"]["bolt_modules"] == {"new_loss": {"weight": .125}}
    # No catalog, or a program with a different set of modules, must not
    # silently disable the configured module in a saved project.
    panel.set_catalog({"version": 1, "modules": []})
    assert panel.choices() == {"new_loss": {"weight": .125}}
    assert panel.checkboxes["new_loss"].isChecked()
    panel.checkboxes["new_loss"].setChecked(False)
    assert panel.choices() == {}


def test_static_only_sees_compatible_modules(qapp):
    from paranam.bolt_module_ui import BoltModuleOptions
    panel = BoltModuleOptions()
    payload = catalog()
    payload["modules"] += catalog("static_supported", static=True)["modules"]
    payload["modules"] += catalog("film")["modules"] + catalog("trainable_ir", static=True)["modules"]
    panel.set_catalog(payload)
    panel.load({}, static=True)
    assert set(panel.checkboxes) == {"static_supported"}
    panel.load({}, static=False)
    assert set(panel.checkboxes) == {"new_loss", "static_supported"}
    panel.deleteLater()


def test_explicit_module_cannot_be_ignored_by_legacy_engine(tmp_path):
    from paranam.fast_cpu_training import run
    job = make_job(tmp_path, bolt_modules={"new_loss": {"weight": .125}})
    with pytest.raises(ValueError, match="previous training engine cannot run them"):
        run(job)


@pytest.mark.skipif(not os.environ.get("PARANAM_TEST_BOLT_CHECK"), reason="requires built Bolt with CPU training")
def test_built_module_trains_on_cpu(tmp_path, monkeypatch):
    monkeypatch.delenv("PARANAM_BOLT", raising=False)
    executable = bolt_training.BUNDLED
    catalog_json = json.loads(subprocess.check_output([str(executable), "help", "modules", "--json"]))
    options = parse_catalog(catalog_json)["rms_level"]["options"]
    choices = {"rms_level": {option["name"]: option["default"] for option in options}}
    job = make_job(tmp_path, bolt_modules=choices)
    spec = read(job / "spec.json")
    spec["preferences"]["device"] = "cpu"
    spec["preferences"]["advanced_training"]["fast_cpu_vulkan"] = False
    spec["learning"]["rms_loss_normalization"] = False
    save(job / "spec.json", spec)
    assert bolt_training.check(executable, job, tmp_path) is None
    bolt_training.run(job)
    progress = read(job / "progress.json")
    assert progress["status"] == "completed" and progress["completed_epoch"] == 2
    from pathlib import Path
    model = read(Path(progress["export"]))
    assert model["metadata"]["training"]["backend"] == "Bolt"
    assert model["metadata"]["training"]["modules"]["rms_level"] == choices["rms_level"]
