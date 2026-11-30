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


def test_submodel_architecture_choices_and_legacy_recipe_are_preserved(window, workspace):
    from paranam.recipes import training_preset
    workspace.preferences["advanced_parametric"] = training_preset("HyperWaveNet")
    window._attach(workspace)
    selector = window.advanced_fields["hypernetwork_recipe"]
    assert window.advanced_panel.layout().labelForField(selector).text() == "Submodel architecture"
    assert [selector.itemText(i) for i in range(selector.count())] == ["HyperWavenet", "FiLMA2 Neural (experimental)", "FiLMA2 Linear (experimental)"]
    assert selector.findData("HyperWaveNet") == -1
    assert selector.currentData() == "HyperA2"
    window.save_preferences()
    assert Workspace(workspace.directory).training_options()["hypernetwork_recipe"] == "HyperWaveNet"
    assert workspace.training_options()["branch_loss_reduction"] == "mean"
    window.apply_training_preset()
    assert workspace.training_options() == training_preset("HyperA2")
