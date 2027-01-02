from types import SimpleNamespace

import pytest
import torch

from nam.capture.project import atomic_write_json
from nam.train.lightning_module import LightningModule
from nam.train.parametric import _ParametricLightningModule
from paranam import training
from paranam.recipes import training_preset
from paranam.training_log import TrainingLog, epoch_line
from paranam.workspace import Workspace, read_json
from tests.paranam.test_advanced_training import ready
from tests.paranam.test_training import tiny_job


def test_log_keeps_all_epochs_and_replaces_live_updates_across_reads(tmp_path):
    path = tmp_path / "worker.log"
    old = "An earlier diagnostic message " * 1000 + "\n"
    path.write_bytes(old.encode())
    reader = TrainingLog(path)
    assert reader.read() == old
    for epoch in range(1, 126):
        with path.open("ab") as stream:
            stream.write(
                (
                    "\r" + epoch_line(epoch, 125, "Full + Lite", 0.1, "Training") + "\r"
                ).encode()
            )
        reader.read()
        with path.open("ab") as stream:
            stream.write(
                (
                    epoch_line(epoch, 125, "Full + Lite", 1, "Validation ESR") + "\n"
                ).encode()
            )
    text = reader.read()
    assert text.startswith(old)
    assert text.count("Epoch ") == 125
    assert "Training" not in text
    with path.open("ab") as stream:
        stream.write(b"warning\r")
    reader.read()
    with path.open("ab") as stream:
        stream.write(b"\n\x1b[31merror\x1b[0m\n\xc3")
    reader.read()
    with path.open("ab") as stream:
        stream.write(b"\xa8\n")
    assert reader.read().endswith("warning\nerror\nè\n")
    path.write_text("new log\n", encoding="utf-8")
    assert reader.read() == "new log\n"


@pytest.mark.parametrize("kind", ["static", "parametric"])
@pytest.mark.parametrize("enabled", [False, True])
def test_controls_reach_training_and_disabling_scan_avoids_work(
    workspace, monkeypatch, kind, enabled
):
    workspace.preferences["capture_type"] = kind
    workspace.preferences["advanced_" + kind] = dict(
        gradient_clipping=enabled,
        gradient_clip_val=0.75,
        check_nonfinite_gradients=enabled,
        hypernetwork_learning_rate=0.0007,
    )
    workspace.generate_plan()
    ready(workspace)
    job = training.make_job(workspace)
    spec = read_json(job / "spec.json")
    assert spec["model"]["check_nonfinite_gradients"] is enabled
    assert spec["learning"]["trainer"].get("gradient_clip_val") == (
        0.75 if enabled else None
    )
    module_class = (
        _ParametricLightningModule if kind == "parametric" else LightningModule
    )
    module = module_class.init_from_config(spec["model"])
    optimizer = module.configure_optimizers()["optimizer"]
    if kind == "parametric":
        assert optimizer.param_groups[-1]["lr"] == pytest.approx(0.0007)
    monkeypatch.setattr(module, "clip_gradients", lambda *args, **kwargs: None)
    parameter = next(module.parameters())
    parameter.grad = torch.full_like(parameter, float("nan"))
    if not enabled:
        monkeypatch.setattr(
            torch,
            "isfinite",
            lambda *args, **kwargs: pytest.fail("Disabled scan executed"),
        )
    module.configure_gradient_clipping(optimizer, gradient_clip_val=None)
    assert (parameter.grad is None) is enabled
    (job / "resume-0.ckpt").touch()
    assert training.job_can_resume(workspace, job)
    workspace.preferences["advanced_" + kind]["check_nonfinite_gradients"] = not enabled
    assert not training.job_can_resume(workspace, job)


def test_presets_and_independent_hypernetwork_lr_are_saved(window, workspace):
    window._attach(workspace)
    selector = window.advanced_fields["hypernetwork_recipe"]
    selector.setCurrentIndex(selector.findData("HyperA2"))
    window.apply_training_preset()
    assert window.batch_size.value() == 16
    assert window.advanced_fields["learning_rate"].value() == 0.004
    assert window.advanced_fields["hypernetwork_learning_rate"].value() == 0.001
    assert window.advanced_fields["optimizer"].currentData() == "Adam"
    assert window.advanced_fields["lr_decay_factor"].currentData() == 1
    assert window.advanced_fields["hypernetwork_lr_decay_factor"].currentData() == 1
    assert window.advanced_fields["rate_preset"].currentData() == "a2_dataset_sqrt"
    assert window.advanced_fields["hypernetwork_rate_preset"].currentData() == "a2_dataset_sqrt"
    assert window.advanced_fields["dual_floor_db"].value() == 80.0
    assert window.advanced_fields["hypernetwork_rank"].value() == 4
    window.advanced_fields["hypernetwork_learning_rate"].setValue(0.0013)
    window.advanced_fields["learning_rate"].setValue(0.003)
    assert window.advanced_fields["hypernetwork_learning_rate"].value() == 0.0013
    reopened = Workspace(workspace.directory)
    assert reopened.training_options()["hypernetwork_learning_rate"] == 0.0013
    ready(reopened)
    spec = read_json(training.make_job(reopened) / "spec.json")
    hyper = spec["model"]["net"]["config"]["hypernet"]
    assert hyper["mode"] == "low_rank" and hyper["rank"] == 4
    assert hyper["selector"] == {"exclude_suffixes": ["_conv.weight"]}
    assert spec["model"]["loss"]["training_recipe"] == "a2"
    configured = _ParametricLightningModule.init_from_config(
        spec["model"]
    ).configure_optimizers()
    optimizers, schedules = configured
    assert optimizers[0].param_groups[-1]["lr"] == pytest.approx(0.0013)
    assert len(schedules) == 2
    assert all(schedule["interval"] == "step" for schedule in schedules)
    selector.setCurrentIndex(selector.findData("HyperA2"))
    window.apply_training_preset()
    assert window.batch_size.value() == 16
    preset_options = workspace.training_options()
    assert preset_options == training_preset("HyperA2")
    window.batch_size.setValue(8)
    window.advanced_fields["learning_rate"].setValue(0.01)
    window.advanced_fields["lr_decay_factor"].setCurrentIndex(
        window.advanced_fields["lr_decay_factor"].findData(4))
    window.advanced_fields["hypernetwork_rank"].setValue(2)
    window.advanced_fields["dual_floor_db"].setValue(40)
    window.reset_advanced_options()
    assert window.batch_size.value() == 16
    assert workspace.training_options() == preset_options
    assert window.advanced_fields["lr_decay_factor"].currentData() == 1
    assert window.advanced_fields["hypernetwork_rank"].value() == 4
    assert window.advanced_fields["dual_floor_db"].value() == 80.0


def test_043_resume_keeps_saved_recipe_when_controls_are_default(workspace):
    ready(workspace)
    job = training.make_job(workspace)
    spec = read_json(job / "spec.json")
    for key in (
        "gradient_clipping",
        "gradient_clip_val",
        "check_nonfinite_gradients",
        "hypernetwork_learning_rate",
        "hypernetwork_recipe",
    ):
        spec["preferences"]["advanced_training"].pop(key)
    spec["model"].pop("check_nonfinite_gradients")
    spec["fingerprint"] = workspace.fingerprint(include_gradient_safety=False)
    atomic_write_json(job / "spec.json", spec)
    (job / "resume-0.ckpt").touch()
    assert training.job_can_resume(workspace, job)
    workspace.preferences["advanced_parametric"] = dict(
        hypernetwork_learning_rate=0.002
    )
    assert not training.job_can_resume(workspace, job)


@pytest.mark.parametrize("fail_export", [False, True])
def test_export_request_while_training_does_not_stop_training(
    workspace, monkeypatch, fail_export
):
    job = tiny_job(workspace, monkeypatch)
    target = workspace.directory / "intermediate.pnam"
    if fail_export:

        def fail(*args, **kwargs):
            raise OSError("Test export failure")

        monkeypatch.setattr(training, "export_best_model", fail)
    original = _ParametricLightningModule.training_step

    def request_at_second_epoch(module, *args, **kwargs):
        if module.current_epoch == 1:
            atomic_write_json(
                job / "export-request.json", dict(id="test", path=str(target))
            )
        return original(module, *args, **kwargs)

    monkeypatch.setattr(
        _ParametricLightningModule, "training_step", request_at_second_epoch
    )
    training.run_job(job)
    assert training.job_progress(job)["status"] == "completed"
    result = read_json(job / "export-result.json")
    if fail_export:
        assert result.get("ok") is False and "Test export failure" in result["error"]
        assert not target.exists()
        return
    assert result.get("ok"), result
    model = read_json(target)
    assert model["architecture"] == "ParametricSlimmableContainer"
    assert model["config"]["params"][0]["name"] == "Gain"
    assert not target.with_suffix(".nam").exists()
    assert len(model["config"]["submodels"]) == 2
    assert model["metadata"]["training"]["intermediate"] is True
    assert model["metadata"]["training"]["epoch_full"] == 1
    assert model["metadata"]["input_level_dbu"] == 18
    history = training.job_progress(job)["esr_history"]
    assert [entry["epoch"] for entry in history] == [1, 2]


@pytest.mark.parametrize("kind", ["static", "parametric"])
def test_export_combines_independently_best_epochs_and_preserves_rng(
    workspace, monkeypatch, kind
):
    from nam.train.lightning_module import PackedLightningModule, PackedBestCheckpoint
    from nam.models.parametric import HyperA2

    if kind == "static":
        from tests.paranam.test_static import static_workspace

        workspace = static_workspace(workspace)
        ready(workspace)
        job = training.make_job(workspace)
        monkeypatch.setattr(
            "nam.models.base._Base._metadata_loudness", lambda *a, **kw: -20.0
        )
        monkeypatch.setattr(
            "nam.models.base._Base._metadata_gain", lambda *a, **kw: 0.5
        )
    else:
        job = tiny_job(workspace, monkeypatch)
    spec = read_json(job / "spec.json")
    spec["model"].setdefault("metadata", {})[
        "training"
    ] = "Keep my custom training metadata"
    if kind == "static":
        spec["static_captures"][0].setdefault("metadata", {})[
            "training"
        ] = "Keep my custom training metadata"
    models, paths, expected = {}, {}, {}
    for index, size in enumerate(("full", "lite")):
        cls = PackedLightningModule if kind == "static" else _ParametricLightningModule
        models[size] = cls.init_from_config(spec["model"])
        models[size].net.sample_rate = 48000
        models[size].eval()
        if kind == "parametric":
            with torch.no_grad():
                for branch in models[size].net._branches.values():
                    branch._hypernet._final.weight.normal_(0, 0.003)
        checkpoint = dict(epoch=index * 2, state_dict=models[size].state_dict())
        models[size].on_save_checkpoint(checkpoint)
        paths[size] = job / f"best-{size}.ckpt"
        torch.save(checkpoint, paths[size])
        net = models[size].net
        if kind == "static":
            net.export(job, basename=f"expected-{size}")
            expected[size] = read_json(job / f"expected-{size}.nam")
    trainer = SimpleNamespace(
        checkpoint_callbacks=[
            SimpleNamespace(
                monitor=f"ESR_{size}",
                best_model_path=str(paths[size]),
                best_model_score=torch.tensor(0.01 if size == "full" else 0.02),
            )
            for size in ("full", "lite")
        ]
    )
    if kind == "static":
        packed = PackedBestCheckpoint()
        packed.best = {
            i: dict(
                checkpoint_path=str(paths[size]),
                best_metric=0.01 if size == "full" else 0.02,
            )
            for i, size in enumerate(("lite", "full"))
        }
        trainer.callbacks = [packed]
    before = torch.get_rng_state()
    target = job / ("snapshot.nam" if kind == "static" else "snapshot.pnam")
    training.export_best_model(trainer, spec, 0, target)
    assert torch.equal(before, torch.get_rng_state())
    exported = read_json(target)
    if kind == "static":
        assert exported["architecture"] == "SlimmableContainer"
        for index, size in enumerate(("lite", "full")):
            assert (
                exported["config"]["submodels"][index]["model"]["weights"]
                == expected[size]["config"]["submodels"][index]["model"]["weights"]
            )
    else:
        assert exported["architecture"] == "ParametricSlimmableContainer"
        restored = HyperA2.init_from_config(exported["config"]).eval()
        restored.import_weights(exported["weights"])
        assert restored.param_specs == models["full"].net.param_specs
        signal = 0.1 * torch.randn(restored.receptive_field + 15)
        with torch.no_grad():
            for size in ("full", "lite"):
                restored.set_size(size)
                source = models[size].net.branch(size)
                torch.testing.assert_close(
                    torch.from_numpy(restored.branch(size)._export_weights()),
                    torch.from_numpy(source._export_weights()),
                    rtol=0,
                    atol=0,
                )
                outputs = []
                for setting in (2.0, 8.0):
                    params = torch.tensor([setting])
                    output = restored(signal, params, pad_start=False)
                    torch.testing.assert_close(
                        output, source(signal, params, pad_start=False)
                    )
                    outputs.append(output)
                assert not torch.equal(
                    *outputs
                ), "Exported knobs no longer affect the audio"
        assert not target.with_suffix(".nam").exists()
    assert exported["metadata"]["training"] == "Keep my custom training metadata"
    metadata = exported["metadata"]["paranam_training"]
    assert metadata["intermediate"] is True
    assert metadata["epoch_full"] == 1 and metadata["epoch_lite"] == 3


def test_esr_chart_handles_missing_and_nonfinite_scores(qapp):
    from paranam.esr_chart import ESRChart

    chart = ESRChart()
    chart.resize(640, 200)
    chart.set_history(
        [
            dict(epoch=1, full=0.03, lite=0.04),
            dict(epoch=2, full=float("inf"), lite=None),
            dict(epoch=3, full=0.02, lite=0.025),
        ]
    )
    assert not chart.grab().isNull()
    chart.set_history([])
    assert not chart.grab().isNull()


@pytest.mark.parametrize(
    "kind,extension", [("parametric", ".pnam"), ("static", ".nam")]
)
def test_export_button_selects_the_training_model_format(
    window, workspace, monkeypatch, kind, extension
):
    if kind == "static":
        from tests.paranam.test_static import static_workspace

        workspace = static_workspace(workspace)
    ready(workspace)
    window._attach(workspace)
    job = training.make_job(workspace)
    window.job = job
    window.queue_controller.store.register_legacy(workspace)
    entry = next(
        e for e in window.queue_controller.store.entries() if e["job"] == str(job)
    )
    window.selected_job_id = entry["id"]
    window.queue_controller.active_id = entry["id"]
    dialogs = []

    def choose_file(*args):
        dialogs.append(args)
        return str(workspace.directory / "chosen.wrong"), ""

    monkeypatch.setattr("paranam.wizard.QFileDialog.getSaveFileName", choose_file)
    window.process = object()
    try:
        window.update_enabled()
        assert window.export_best_button.text() == (
            "Export best PNAM" if extension == ".pnam" else "Export best NAM"
        )
        window.export_best_model()
        assert str(dialogs[0][2]).endswith(extension)
        assert "*" + extension in dialogs[0][3]
        request = read_json(job / "export-request.json")
        assert request["path"].endswith("chosen" + extension)
    finally:
        window.process = None
        window.queue_controller.active_id = None


@pytest.mark.parametrize("mode", ["full", "low_rank"])
@pytest.mark.parametrize("condition_dilated", [False, True])
@pytest.mark.parametrize("reduction", ["sum", "mean"])
def test_weight_generation_and_loss_controls_are_independent(
    workspace, mode, condition_dilated, reduction
):
    torch.set_num_threads(1)
    workspace.preferences["advanced_parametric"] = dict(
        hypernetwork_recipe="HyperA2",
        hypernetwork_mode=mode,
        hypernetwork_rank=3,
        condition_dilated_convolutions=condition_dilated,
        branch_loss_reduction=reduction,
        fit_mrstft=False,
    )
    ready(workspace)
    job = training.make_job(workspace)
    spec = read_json(job / "spec.json")
    config = spec["model"]["net"]["config"]["hypernet"]
    assert config["mode"] == mode and config["rank"] == 3
    module = _ParametricLightningModule.init_from_config(spec["model"])
    for branch in module.net._branches.values():
        convolutions = {
            name
            for name in branch._template_parameters
            if name.endswith("_conv.weight")
        }
        assert convolutions
        assert convolutions.issubset(branch._hypernet.target_names) is condition_dilated
        if not condition_dilated:
            assert not convolutions.intersection(branch._hypernet.target_names)
        assert all(
            branch._template_parameters[name].requires_grad for name in convolutions
        )
    module.net.set_uniform_batch_params(True)
    x = 0.1 * torch.randn(1, module.net.receptive_field + 31)
    params, y = torch.tensor([[3.0]]), 0.1 * torch.randn(1, 32)
    module.on_train_epoch_start()
    with torch.no_grad():
        predictions = module.net.forward_sizes(x, params)
        losses = (predictions - y[:, None]).square().mean(dim=(0, 2))
        expected = losses.sum() if reduction == "sum" else losses.mean()
    actual = module.training_step((x, params, y), 0)
    torch.testing.assert_close(actual, expected)
    actual.backward()
    for branch in module.net._branches.values():
        assert any(
            p.grad is not None and p.grad.abs().sum() > 0
            for name, p in branch._template_parameters.items()
            if name.endswith("_conv.weight")
        )


@pytest.mark.parametrize("kind", ["static", "parametric"])
def test_reset_advanced_settings_matches_a_new_project(window, workspace, tmp_path, kind):
    fresh = Workspace.create(tmp_path / "Fresh defaults", "Fresh defaults")
    window._attach(workspace)
    window.capture_kind.setCurrentIndex(window.capture_kind.findData(kind))
    window.batch_size.setValue(3)
    window.epochs.setValue(42)
    window.advanced_fields["ny"].setValue(570)
    window.advanced_fields["weight_decay"].setValue(0.023)
    other = "parametric" if kind == "static" else "static"
    previous_other = workspace.training_options(other)
    assert workspace.training_options(kind) != fresh.training_options(kind)

    window.saved_training_preset.setCurrentIndex(0)
    window.load_saved_training_preset()

    restored = Workspace(workspace.directory)
    assert restored.training_options(kind) == fresh.training_options(kind)
    assert restored.training_options(other) == previous_other
    batch_key = "static_batch_size" if kind == "static" else "batch_size"
    assert restored.preferences[batch_key] == window.batch_size.value() == fresh.preferences[batch_key]
    assert window.epochs.value() == restored.preferences["epochs"] == (200 if kind == "parametric" else 42)
    assert window.advanced_fields["ny"].value() == 8192


def test_generation_controls_persist_and_presets_reset_visible_values(
    window, workspace
):
    window._attach(workspace)
    fields = window.advanced_fields
    rank = fields["hypernetwork_rank"]
    form = window.advanced_panel.layout()
    assert form.labelForField(rank).text() == "Rank"
    assert not form.isRowVisible(rank)
    assert not rank.isEnabled()
    fields["hypernetwork_mode"].setCurrentIndex(
        fields["hypernetwork_mode"].findData("low_rank")
    )
    assert form.isRowVisible(rank)
    assert rank.isEnabled()
    rank.setValue(3)
    fields["condition_dilated_convolutions"].setChecked(False)
    fields["branch_loss_reduction"].setCurrentIndex(
        fields["branch_loss_reduction"].findData("mean")
    )
    options = Workspace(workspace.directory).training_options()
    assert (
        options["hypernetwork_mode"] == "low_rank" and options["hypernetwork_rank"] == 3
    )
    assert options["condition_dilated_convolutions"] is False
    assert options["branch_loss_reduction"] == "mean"
    fields["hypernetwork_mode"].setCurrentIndex(
        fields["hypernetwork_mode"].findData("full")
    )
    assert not form.isRowVisible(rank)
    assert not rank.isEnabled()
    assert not fields["condition_dilated_convolutions"].isChecked()
    assert fields["branch_loss_reduction"].currentData() == "mean"
    fields["hypernetwork_mode"].setCurrentIndex(fields["hypernetwork_mode"].findData("low_rank"))
    assert form.isRowVisible(rank)
    assert rank.value() == 3
    for preset in ("HyperA2", "FiLMA2 Neural", "FiLMA2 Linear"):
        fields["a2_activation"].setCurrentIndex(fields["a2_activation"].findData("Fasttanh"))
        fields["mrstft_floor_dbfs"].setValue(-80.0)
        fields["synthetic_mute_loss_weight"].setValue(2.5)
        changed = Workspace(workspace.directory).training_options()
        assert changed["synthetic_mute_loss_weight"] == 2.5
        assert changed["a2_activation"] == "Fasttanh"
        assert changed["mrstft_floor_dbfs"] == -80.0
        fields["hypernetwork_recipe"].setCurrentIndex(
            fields["hypernetwork_recipe"].findData(preset)
        )
        window.apply_training_preset()
        assert workspace.training_options() == training_preset(preset)
        assert fields["a2_activation"].currentData() == "LeakyReLU"
        assert fields["mrstft_floor_dbfs"].value() == -300.0
        assert fields["synthetic_mute_loss_weight"].value() == 1.0
        assert fields["trainable_ir_taps"].currentData() == 0
    window.capture_kind.setCurrentIndex(window.capture_kind.findData("static"))
    for key in (
        "hypernetwork_mode",
        "hypernetwork_rank",
        "condition_dilated_convolutions",
        "branch_loss_reduction",
    ):
        assert not fields[key].isEnabled()


def test_trainable_ir_static_only_and_relative_energy_floor_help(window, workspace):
    window._attach(workspace)
    fields = window.advanced_fields
    form = window.advanced_panel.layout()
    ir = fields["trainable_ir_taps"]
    floor = fields["dual_floor_db"]

    assert form.labelForField(ir).text() == "Trainable impulse response"
    assert not form.isRowVisible(ir)
    assert not ir.isEnabled()
    assert "median energy" in floor.toolTip()
    assert "Lower values" in floor.toolTip()
    assert form.labelForField(floor).toolTip() == floor.toolTip()

    window.capture_kind.setCurrentIndex(window.capture_kind.findData("static"))
    assert form.isRowVisible(ir)
    assert ir.isEnabled()
    ir.setCurrentIndex(ir.findData(64))
    assert Workspace(workspace.directory).training_options("static")["trainable_ir_taps"] == 64

    window.capture_kind.setCurrentIndex(window.capture_kind.findData("parametric"))
    assert not form.isRowVisible(ir)
    assert not ir.isEnabled()
    assert Workspace(workspace.directory).training_options("parametric")["trainable_ir_taps"] == 0

    window.capture_kind.setCurrentIndex(window.capture_kind.findData("static"))
    assert form.isRowVisible(ir)
    assert ir.currentData() == 64


def test_mrstft_soft_floor_steps_save_without_capture_plan_refresh(window, workspace, monkeypatch):
    window._attach(workspace)
    floor = window.advanced_fields["mrstft_floor_dbfs"]
    floor.setValue(-80.0)
    refreshes = []
    monkeypatch.setattr(window, "refresh_recommendation", lambda *a, **kw: refreshes.append(True))
    step = floor.singleStep()

    floor.stepUp()
    assert floor.value() == pytest.approx(-80.0 + step)
    assert Workspace(workspace.directory).training_options()["mrstft_floor_dbfs"] == pytest.approx(-80.0 + step)
    floor.stepDown()
    assert floor.value() == pytest.approx(-80.0)
    assert Workspace(workspace.directory).training_options()["mrstft_floor_dbfs"] == pytest.approx(-80.0)
    assert refreshes == []


@pytest.mark.parametrize("legacy", [False, True])
def test_existing_044_job_resumes_only_with_matching_generation(workspace, legacy):
    from tests.paranam.legacy_recipes import legacy_hyperwavenet_preset
    recipe = legacy_hyperwavenet_preset() if legacy else training_preset("HyperA2")
    workspace.preferences["advanced_parametric"] = recipe
    ready(workspace)
    job = training.make_job(workspace)
    spec = read_json(job / "spec.json")
    for key in (
        "hypernetwork_mode",
        "hypernetwork_rank",
        "condition_dilated_convolutions",
        "branch_loss_reduction",
    ):
        spec["preferences"]["advanced_training"].pop(key)
    spec["fingerprint"] = workspace.fingerprint(include_hypernetwork_controls=False)
    atomic_write_json(job / "spec.json", spec)
    (job / "resume-0.ckpt").touch()
    assert training.job_can_resume(workspace, job)
    for key, value in dict(
        hypernetwork_mode="full",
        condition_dilated_convolutions=True,
        branch_loss_reduction="sum" if legacy else "mean",
    ).items():
        workspace.preferences["advanced_parametric"] = {
            **recipe,
            key: value,
        }
        assert not training.job_can_resume(workspace, job)



@pytest.mark.parametrize("kind", ["static", "parametric"])
def test_cpu_and_gpu_use_same_advanced_panel(window, workspace, kind):
    window._attach(workspace)
    window.capture_kind.setCurrentIndex(window.capture_kind.findData(kind))
    window.advanced_toggle.setChecked(True)
    form = window.advanced_panel.layout()
    window.accelerator.setCurrentIndex(window.accelerator.findData("cpu"))
    window._refresh_engine_settings()
    keys = ("optimizer", "learning_rate", "weight_decay", "fit_mrstft",
            "mrstft_weight", "gradient_clipping", "gradient_clip_val",
            "check_nonfinite_gradients", "deterministic_training",
            "snr_weighted_loss_normalization", "checkpoint_method", "checkpoint_alpha")
    before = {key: (form.isRowVisible(window.advanced_fields[key]),
                    window.advanced_fields[key].isEnabled()) for key in keys}
    window.accelerator.setCurrentIndex(window.accelerator.findData("gpu"))
    window._refresh_engine_settings()
    assert not window.advanced_panel.isHidden()
    assert window.native_advanced_panel.isHidden()
    assert before == {key: (form.isRowVisible(window.advanced_fields[key]),
                            window.advanced_fields[key].isEnabled()) for key in keys}
    assert not form.isRowVisible(window.advanced_fields["cudnn_benchmark"])



def test_cpu_advanced_options_visibility_persistence_and_reset(window, workspace):
    from paranam.fast_cpu_options import FAST_CPU_DEFAULTS
    window._attach(workspace)
    window.advanced_toggle.setChecked(True)
    fields = window.advanced_fields
    engine = window.accelerator
    index = engine.findData("cpu")
    engine.model().item(index).setEnabled(True)
    engine.setCurrentIndex(engine.findData("gpu"))
    form = window.advanced_panel.layout()
    keys = (FAST_CPU_DEFAULTS.keys() & fields.keys()) - {"fast_cpu_vulkan_16bit", "fast_cpu_vulkan_on_device", "fast_cpu_vulkan_mrstft_residual",
        "fast_cpu_vulkan_async_validation", "fast_cpu_threads", "fast_cpu_profile"}
    for key in keys:
        assert not form.isRowVisible(fields[key])
    engine.setCurrentIndex(index)
    for key in keys:
        assert form.isRowVisible(fields[key])
    assert not form.isRowVisible(fields["fast_cpu_vulkan_16bit"])
    assert not form.isRowVisible(fields["fast_cpu_vulkan_mrstft_residual"])
    assert "fast_cpu_vulkan_on_device" not in fields
    assert "fast_cpu_vulkan_double_buffer" not in fields
    residual = fields["fast_cpu_mrstft_residual"]
    assert residual.text() == "MRSTFT residual FFT (experimental - significantly slows down training)"
    assert not residual.isChecked()
    fields["fit_mrstft"].setChecked(True)
    assert residual.isEnabled()
    residual.setChecked(True)
    fields["fit_mrstft"].setChecked(False)
    assert not residual.isEnabled() and residual.isChecked()
    fields["fit_mrstft"].setChecked(True)
    assert residual.isEnabled() and residual.isChecked()
    fields["fast_cpu_threads"].setValue(12)
    fields["fast_cpu_profile"].setChecked(True)
    assert "fast_cpu_autotune" not in fields
    assert "fast_cpu_mrstft" not in fields
    fields["deterministic_training"].setChecked(True)
    assert fields["fast_cpu_threads"].isEnabled()
    fields["deterministic_training"].setChecked(False)
    assert fields["fast_cpu_threads"].isEnabled()
    reopened = Workspace(workspace.directory)
    opts = reopened.training_options()
    assert (opts["fast_cpu_threads"], opts["fast_cpu_profile"]) == (12, True)
    assert opts["fast_cpu_mrstft_residual"] is True
    for other in ("gpu", "kaggle", "colab_auto"):
        engine.setCurrentIndex(engine.findData(other))
        assert not form.isRowVisible(residual)
        assert residual.isChecked()
    engine.setCurrentIndex(engine.findData("gpu"))
    engine.setCurrentIndex(index)
    assert fields["fast_cpu_threads"].value() == 12
    window.reset_advanced_options()
    assert all(workspace.training_options()[key] == value for key, value in FAST_CPU_DEFAULTS.items())



@pytest.mark.parametrize("device", ["gpu", "cpu", "kaggle", "colab_auto"])
def test_four_device_menu_persists_and_uses_correct_options(window, workspace, monkeypatch, device):
    from paranam import fast_cpu_model, gpugrad_model, fast_cpu_options
    from paranam.queue_controller import QueueController
    monkeypatch.setattr(fast_cpu_model, "available", lambda: True)
    monkeypatch.setattr(gpugrad_model, "gpu_available", lambda: True)
    monkeypatch.setattr(QueueController, "_auto_has_gpu", staticmethod(lambda: True))
    monkeypatch.setattr(fast_cpu_options, "_automatic_gpu_name", lambda: "Test GPU")
    workspace.preferences["device"] = device
    workspace.save()
    window._attach(workspace)
    engine = window.accelerator
    assert [engine.itemData(i) for i in range(engine.count())] == ["auto", "gpu", "cpu", "kaggle", "colab_auto"]
    assert [engine.itemText(i) for i in range(engine.count())] == ["Auto", "GPU", "CPU", "Kaggle", "Colab"]
    assert engine.currentData() == device
    assert engine.model().item(engine.findData(device)).isEnabled()
    window.advanced_toggle.setChecked(True)
    form = window.advanced_panel.layout()
    assert form.isRowVisible(window.advanced_fields["fast_cpu_profile"])
    assert not form.isRowVisible(window.advanced_fields["cudnn_benchmark"])
    assert Workspace(workspace.directory).preferences["device"] == device
    if device in ("gpu", "cpu"):
        assert window.queue_controller._local_slot({"device": device}) == device
    assert window.queue_controller._local_slot({"device": "auto"}) == "gpu"


def test_unavailable_gpu_device_is_disabled_and_auto_resolves(window, workspace, monkeypatch):
    from paranam import gpugrad_model, fast_cpu_options
    from paranam.queue_controller import QueueController
    monkeypatch.setattr(gpugrad_model, "gpu_available", lambda: False)
    monkeypatch.setattr(gpugrad_model, "available", lambda: False)
    monkeypatch.setattr(gpugrad_model, "cpu_available", lambda: True)
    monkeypatch.setattr(QueueController, "_auto_has_gpu", staticmethod(lambda: False))
    monkeypatch.setattr(fast_cpu_options, "_automatic_gpu_name", lambda: None)
    workspace.preferences["device"] = "auto"
    window._attach(workspace)
    engine = window.accelerator
    # Keep Auto selected while resolving its execution device to CPU.
    assert engine.currentData() == "auto"
    assert fast_cpu_options.resolve_automatic_device(workspace.preferences) == "cpu"
    assert not engine.model().item(engine.findData("gpu")).isEnabled()
    assert engine.model().item(engine.findData("cpu")).isEnabled()


def test_cloud_cpugrad_default_on_new_projects(window, tmp_path, monkeypatch):
    from paranam import cloud_vulkan
    monkeypatch.setattr(cloud_vulkan, "available", lambda: True)
    fresh = Workspace.create(tmp_path / "Cloud defaults", "Cloud defaults")
    assert fresh.preferences["cloud_training_engine"] == "vulkan"
    window._attach(fresh)
    window.accelerator.setCurrentIndex(window.accelerator.findData("kaggle"))
    # No cloud engine choice remains: Kaggle/Colab always run cpugrad GPU.
    assert window.cloud_training_engine.currentData() == "vulkan"
    assert window.cloud_training_engine.count() == 1
    window._attach(Workspace(fresh.directory))
    assert window.cloud_training_engine.currentData() == "vulkan"


def test_cloud_training_engine_choice_is_removed(window, workspace):
    window._attach(workspace)
    for device in ("gpu", "cpu", "kaggle", "colab_auto"):
        window.accelerator.setCurrentIndex(window.accelerator.findData(device))
        assert not window.cloud_engine_form.isRowVisible(window.cloud_training_engine)
    assert Workspace(workspace.directory).preferences["cloud_training_engine"] == "vulkan"

def test_decay_factor_selectors_fit_longest_current_value(window):
    from PySide6.QtWidgets import QStyle, QStyleOptionComboBox
    for key in ("lr_decay_factor", "hypernetwork_lr_decay_factor"):
        combo = window.advanced_fields[key]
        combo.ensurePolished()
        combo.resize(combo.sizeHint())
        option = QStyleOptionComboBox()
        combo.initStyleOption(option)
        rect = combo.style().subControlRect(
            QStyle.ComplexControl.CC_ComboBox, option,
            QStyle.SubControl.SC_ComboBoxEditField, combo,
        )
        assert rect.width() >= max(
            combo.fontMetrics().horizontalAdvance(combo.itemText(i))
            for i in range(combo.count())
        )



@pytest.mark.parametrize("key", ["fast_cpu_vulkan_16bit", "fast_cpu_vulkan_mrstft_residual",
                                   "fast_cpu_vulkan_async_validation"])
def test_gpu_option_default_and_visible_for_gpu(window, workspace, monkeypatch, key):
    from paranam import fast_cpu_model, gpugrad_model, cloud_vulkan, fast_cpu_options
    from paranam.queue_controller import QueueController
    monkeypatch.setattr(fast_cpu_model, "available", lambda: True)
    monkeypatch.setattr(gpugrad_model, "gpu_available", lambda: True)
    monkeypatch.setattr(cloud_vulkan, "available", lambda: True)
    monkeypatch.setattr(QueueController, "_auto_has_gpu", staticmethod(lambda: True))
    monkeypatch.setattr(fast_cpu_options, "_automatic_gpu_name", lambda: "Test GPU")
    workspace.preferences["device"] = "auto"
    window._attach(workspace)
    window.advanced_toggle.setChecked(True)
    field = window.advanced_fields[key]
    form = window.advanced_panel.layout()
    # Fixture workspace is parametric: residual defaults on only for static.
    default = key == "fast_cpu_vulkan_16bit"
    assert form.isRowVisible(field) and field.isChecked() == default
    if key == "fast_cpu_vulkan_16bit":
        assert field.text() == "16-bit GPU training"
        field.setChecked(False)
        assert Workspace(workspace.directory).training_options()[key] is False
    field.setChecked(True)
    assert Workspace(workspace.directory).training_options()[key] is True
    for device, visible in (("gpu", True), ("cpu", False)):
        window.accelerator.setCurrentIndex(window.accelerator.findData(device))
        assert form.isRowVisible(field) == visible
        assert field.isChecked()
    for device in ("kaggle", "colab_auto"):
        window.accelerator.setCurrentIndex(window.accelerator.findData(device))
        assert form.isRowVisible(field)
    window.accelerator.setCurrentIndex(window.accelerator.findData("gpu"))
    if key == "fast_cpu_vulkan_mrstft_residual":
        assert field.text() == "MRSTFT residual FFT (experimental - significantly slows down training)"
        fit = window.advanced_fields["fit_mrstft"]
        fit.setChecked(False)
        assert not field.isEnabled() and field.isChecked()
        fit.setChecked(True)
        assert field.isEnabled()
    window.reset_advanced_options()
    assert field.isChecked() == default
    assert Workspace(workspace.directory).training_options()[key] == default


def test_hypernetwork_activation_selector_defaults_and_legacy_fingerprint(window, workspace):
    from nam._hyper_activations import HIDDEN_ACTIVATIONS
    ready(workspace)
    window._attach(workspace)
    fields = window.advanced_fields
    recipe, activation = fields["hypernetwork_recipe"], fields["hypernetwork_activation"]
    assert activation.findData("default") == -1
    assert tuple(activation.itemData(i) for i in range(activation.count())) == HIDDEN_ACTIVATIONS
    assert activation.currentData() == "LeakyReLU"
    window.save_preferences()
    assert workspace.training_options()["hypernetwork_activation"] == "default"
    fingerprint = workspace.fingerprint()
    window.load_advanced_options("parametric")
    window.save_preferences()
    assert workspace.fingerprint() == fingerprint
    activation.setCurrentIndex(activation.findData("Tanh"))
    assert Workspace(workspace.directory).training_options()["hypernetwork_activation"] == "Tanh"
    for name, expected in (("FiLMA2 Neural","LeakyReLU"),("FiLMA2 Linear","ReLU"),("HyperA2","LeakyReLU")):
        recipe.setCurrentIndex(recipe.findData(name))
        window.apply_training_preset()
        assert activation.currentData() == expected
        assert window.advanced_panel.layout().isRowVisible(activation) == (name != "FiLMA2 Linear")
        if name != "FiLMA2 Linear":
            activation.setCurrentIndex(activation.findData("Sine"))
    # Previously explicit defaults were hashed; preserve their stored spelling.
    workspace.preferences["advanced_parametric"]["hypernetwork_activation"] = "LeakyReLU"
    workspace.save()
    fingerprint = workspace.fingerprint()
    window.load_advanced_options("parametric")
    assert activation.currentData() == "LeakyReLU"
    window.save_preferences()
    assert workspace.training_options()["hypernetwork_activation"] == "LeakyReLU"
    assert workspace.fingerprint() == fingerprint


def test_film_neural_legacy_activation_and_new_preset(window, workspace):
    from paranam.recipes import training_preset

    legacy = training_preset("FiLMA2 Neural")
    legacy.pop("hypernetwork_activation")
    workspace.preferences["advanced_parametric"] = legacy
    workspace.preferences["batch_size"] = 12
    ready(workspace)
    window._attach(workspace)
    fingerprint = workspace.fingerprint()
    activation = window.advanced_fields["hypernetwork_activation"]
    assert activation.currentData() == "ReLU"
    window.save_preferences()
    assert workspace.training_options()["hypernetwork_activation"] == "default"
    assert workspace.fingerprint() == fingerprint

    window.apply_training_preset()
    assert activation.currentData() == "LeakyReLU"
    assert workspace.training_options()["hypernetwork_activation"] == "LeakyReLU"
    assert workspace.fingerprint() != fingerprint

    activation.setCurrentIndex(activation.findData("ReLU"))
    assert workspace.training_options()["hypernetwork_activation"] == "ReLU"
    window.load_advanced_options("parametric")
    window.save_preferences()
    assert activation.currentData() == "ReLU"
    assert workspace.training_options()["hypernetwork_activation"] == "ReLU"
