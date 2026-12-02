import pytest

from paranam import training
from paranam.workspace import Workspace, read_json
from tests.paranam.test_advanced_training import ready


@pytest.mark.parametrize("recipe,layers", [("HyperA2", 2), ("HyperWaveNet", 0)])
def test_hidden_shape_reaches_model_and_invalidates_checkpoint(workspace, recipe, layers):
    workspace.preferences["advanced_parametric"].update(
        hypernetwork_recipe=recipe, hypernetwork_hidden_size=24,
        hypernetwork_hidden_layers=layers,
    )
    ready(workspace)
    job = training.make_job(workspace)
    spec = read_json(job / "spec.json")
    config = spec["model"]["net"]["config"]["hypernet"]
    assert config["hidden_sizes"] == [24] * layers
    from nam.models.parametric import HyperA2
    model = HyperA2.init_from_config(spec["model"]["net"]["config"])
    assert model is not None
    (job / "resume-0.ckpt").touch()
    assert training.job_can_resume(workspace, job)
    workspace.preferences["advanced_parametric"]["hypernetwork_hidden_layers"] = layers + 1
    assert not training.job_can_resume(workspace, job)


@pytest.mark.parametrize("key,value", [("hypernetwork_hidden_size", 0), ("hypernetwork_hidden_size", True),
    ("hypernetwork_hidden_layers", -1), ("hypernetwork_hidden_layers", 1.5)])
def test_invalid_hidden_shape_is_rejected(workspace, key, value):
    workspace.preferences["advanced_parametric"][key] = value
    ready(workspace)
    with pytest.raises(ValueError, match="Hypernetwork hidden"):
        training.make_job(workspace)


def test_explicit_default_shape_keeps_existing_fingerprint(workspace):
    ready(workspace)
    before = workspace.fingerprint()
    workspace.preferences["advanced_parametric"].update(
        hypernetwork_hidden_size=16, hypernetwork_hidden_layers=1)
    assert workspace.fingerprint() == before


def test_hidden_shape_controls_persist_and_are_unused_for_static_and_film(window, workspace):
    window._attach(workspace)
    fields = window.advanced_fields
    size = fields["hypernetwork_hidden_size"]
    depth = fields["hypernetwork_hidden_layers"]
    form = window.advanced_panel.layout()
    assert (size.value(), depth.value()) == (16, 1)
    size.setValue(32)
    depth.setValue(3)
    reopened = Workspace(workspace.directory)
    assert reopened.training_options()["hypernetwork_hidden_size"] == 32
    assert reopened.training_options()["hypernetwork_hidden_layers"] == 3
    depth.setValue(0)
    assert not size.isEnabled()
    depth.setValue(2)
    assert size.isEnabled()
    fields["hypernetwork_recipe"].setCurrentIndex(fields["hypernetwork_recipe"].findData("FiLMA2 Neural"))
    window.apply_training_preset()
    assert not form.isRowVisible(size) and not form.isRowVisible(depth)
    fields["hypernetwork_recipe"].setCurrentIndex(fields["hypernetwork_recipe"].findData("HyperA2"))
    window.apply_training_preset()
    assert (size.value(), depth.value()) == (16, 1)
    assert form.isRowVisible(size)
    window.capture_kind.setCurrentIndex(window.capture_kind.findData("static"))
    assert not form.isRowVisible(size) and not form.isRowVisible(depth)


def test_submodel_architecture_choices_and_legacy_values_are_preserved(window, workspace):
    from paranam.recipes import training_preset
    from tests.paranam.legacy_recipes import legacy_hyperwavenet_preset
    workspace.preferences["advanced_parametric"] = legacy_hyperwavenet_preset()
    window._attach(workspace)
    selector = window.advanced_fields["hypernetwork_recipe"]
    assert window.advanced_panel.layout().labelForField(selector).text() == "Submodel architecture"
    assert [selector.itemText(i) for i in range(selector.count())] == ["HyperWavenet A2", "FiLMA2 Neural (experimental)", "FiLMA2 Linear (experimental)"]
    assert selector.findData("HyperWaveNet") == -1
    assert selector.currentData() == "HyperA2"
    window.save_preferences()
    assert Workspace(workspace.directory).training_options()["hypernetwork_recipe"] == "HyperA2"
    assert workspace.training_options()["branch_loss_reduction"] == "mean"
    assert workspace.training_options()["learning_rate"] == 0.002
    assert workspace.training_options()["optimizer"] == "AdamW"
    window.apply_training_preset()
    assert workspace.training_options() == training_preset("HyperA2")


def test_legacy_preset_fills_missing_values_without_resetting_explicit_settings(workspace):
    workspace.preferences["advanced_parametric"] = dict(
        hypernetwork_recipe="HyperWaveNet", learning_rate=0.00123, hypernetwork_rank=5)
    options = workspace.training_options()
    assert options["hypernetwork_recipe"] == "HyperA2"
    assert options["learning_rate"] == 0.00123 and options["hypernetwork_rank"] == 5
    assert options["hypernetwork_mode"] == "low_rank"
    assert options["condition_dilated_convolutions"] is False
    assert options["branch_loss_reduction"] == "mean"
    from paranam.recipes import training_preset
    with pytest.raises(ValueError, match="Unknown"):
        training_preset("HyperWaveNet")


def test_existing_legacy_preset_checkpoint_keeps_its_model_and_resume(workspace):
    import copy
    from nam.capture.project import atomic_write_json
    from tests.paranam.legacy_recipes import legacy_hyperwavenet_preset
    workspace.preferences["advanced_parametric"] = legacy_hyperwavenet_preset()
    ready(workspace)
    job = training.make_job(workspace)
    spec = read_json(job / "spec.json")
    assert spec["model"]["net"]["name"] == "HyperA2"
    # Reproduce the old fingerprint's label with identical values and audio.
    legacy = copy.copy(workspace)
    legacy.training_options = lambda kind=None: dict(workspace.training_options(kind), hypernetwork_recipe="HyperWaveNet")
    spec["preferences"]["advanced_training"]["hypernetwork_recipe"] = "HyperWaveNet"
    spec["fingerprint"] = legacy.fingerprint()
    atomic_write_json(job / "spec.json", spec)
    (job / "resume-0.ckpt").touch()
    assert training.job_can_resume(workspace, job)
    workspace.preferences["advanced_parametric"]["hypernetwork_hidden_size"] = 32
    assert not training.job_can_resume(workspace, job)
