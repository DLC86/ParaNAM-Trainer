from itertools import product
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from nam.capture.params import KnobSpec, SwitchSpec
from nam.capture.project import CaptureEntryModel
from paranam.capture_order import order_captures


@pytest.mark.parametrize("mode", ["knobs", "monotonic"])
def test_capture_orders_preserve_entries_and_group_switches(mode):
    controls = [SwitchSpec("Mode", ("A", "B")), KnobSpec("Sustain", 0, 2), KnobSpec("Tone", 0, 2)]
    entries = [CaptureEntryModel(index=i, split="train", y_path=f"captures/{i}.wav",
                                params=dict(zip((c.name for c in controls), values)))
               for i, values in enumerate(product(("A", "B"), range(3), range(3)))]
    ordered = order_captures(entries, controls, mode)
    assert {id(e) for e in ordered} == {id(e) for e in entries}
    if mode == "monotonic":
        assert [e.params["Sustain"] for e in ordered] == sorted(e.params["Sustain"] for e in ordered)
        assert all(ordered[i].params["Tone"] == ordered[i + 1].params["Tone"] for i in range(0, len(ordered), 2))
    assert order_captures(entries, controls, mode) == ordered


@pytest.mark.parametrize("retired_mode", ["serpentine", "random"])
def test_retired_capture_order_migrates_without_changing_plan(workspace, retired_mode):
    from paranam.workspace import Workspace
    workspace.generate_plan()
    original = [e.y_path for e in workspace.project.entries]
    workspace.preferences["capture_order"] = retired_mode
    workspace.save()
    reopened = Workspace(workspace.directory)
    assert reopened.preferences["capture_order"] == "controls"
    assert [e.y_path for e in reopened.project.entries] == original
    with pytest.raises(ValueError, match="Unknown capture order"):
        order_captures(reopened.project.entries, reopened.controls(), retired_mode)


def test_chunk_samples_rotation_shared_inputs_and_queue_snapshot(workspace, tmp_path):
    from paranam.chunk_signals import ESR_GUARD_SAMPLES, RATE, chunk_plan
    from paranam.evaluation import reserve_validation_audio
    from paranam.training_queue import snapshot_workspace
    from paranam.workspace import Workspace
    from nam.capture.export import build_data_config

    source = np.arange(25 * RATE, dtype=np.float64) / (50 * RATE)
    sf.write(workspace.directory / "custom.wav", source, RATE, subtype="FLOAT")
    workspace.preferences.update(input_mode="custom", signal_strategy="chunks", custom_input="custom.wav", chunk_seconds=10,
                                 n_train=5, corners=True)
    workspace.generate_plan()
    manifest = chunk_plan(workspace.directory, workspace.preferences)
    assert [(r["start"], r["stop"]) for r in manifest["chunks"]] == [(10 * RATE, 20 * RATE), (15 * RATE, 25 * RATE)]
    rows = [e for e in workspace.project.entries if e.split == "train"]
    assert rows[0].input_path == rows[2].input_path
    for index, row in enumerate(rows):
        x, rate = sf.read(workspace.directory / row.input_path)
        assert len(x) == 39 * RATE + ESR_GUARD_SAMPLES
        chunk = row.user_metadata["input_chunk"]
        start = manifest["chunks"][chunk["index"]]["start"]
        assert chunk["start_sample"] == start
        assert chunk["stop_sample"] == start + 10 * RATE
        assert chunk["anchor_stop_sample"] == 10 * RATE
        assert start >= 10 * RATE
        np.testing.assert_allclose(x[10 * RATE:20 * RATE], source[:10 * RATE], atol=2e-7)
        np.testing.assert_allclose(x[20 * RATE:30 * RATE], source[start:start + 10 * RATE], atol=2e-7)
        assert not np.any(x[30 * RATE:-9 * RATE])
        row.status = "captured"
        row.delay = 0
        (workspace.directory / row.y_path).parent.mkdir(parents=True, exist_ok=True)
        sf.write(workspace.directory / row.y_path, x * .5, rate, subtype="PCM_24")
    data = build_data_config(workspace.project)
    assert [r["x_path"] for r in data["train"]] == [r.input_path for r in rows]
    reserve_validation_audio(data)
    assert {r["stop_seconds"] for r in data["train"]} == {-9.4}
    assert {r["start_seconds"] for r in data["train_evaluation"]} == {-9.0}
    frozen = snapshot_workspace(workspace, tmp_path / "queue")
    frozen = frozen if isinstance(frozen, Workspace) else Workspace(frozen)
    for original, entry in zip(workspace.project.entries, frozen.project.entries):
        if entry.input_path:
            assert (frozen.directory / entry.input_path).is_file()
            assert entry.user_metadata["input_chunk"] == original.user_metadata["input_chunk"]
            assert (frozen.directory / entry.input_path).read_bytes() == (workspace.directory / original.input_path).read_bytes()
    assert len(set(e.input_path for e in frozen.project.entries if e.split == "train")) <= 2
    assert frozen.desired_train_input() == frozen.project.train_input
    assert (frozen.directory / frozen.preferences["custom_input"]).is_file()


@pytest.mark.parametrize("mode", ["standard", "tts", "trunc", "faverooo"])
def test_chunk_strategy_trains_on_adjustable_bundled_anchor(workspace, mode):
    from paranam.chunk_signals import RATE, chunk_plan
    from paranam.evaluation import reserve_validation_audio
    workspace.preferences.update(input_mode=mode, signal_strategy="chunks", n_train=5,
                                 anchor_seconds=6)
    workspace.generate_plan()
    manifest = chunk_plan(workspace.directory, workspace.preferences)
    assert manifest["chunks"][0]["start"] == 16 * RATE
    assert manifest["chunks"][-1]["stop"] == manifest["source_stop"]
    assert manifest["anchor_start"] == 10 * RATE
    assert manifest["anchor_samples"] == 6 * RATE
    source = workspace.directory / manifest["source"]
    original_prefix, _ = sf.read(source, stop=16 * RATE)
    original_tail, _ = sf.read(source, start=manifest["source_stop"])
    dry_paths = {row.input_path for row in workspace.project.entries if row.split == "train"}
    assert len(dry_paths) > 1
    for chunk in manifest["chunks"]:
        assert chunk["start"] >= 16 * RATE
        assert chunk["stop"] <= manifest["source_stop"]
        if chunk["input_path"] not in dry_paths:
            continue
        x, _ = sf.read(workspace.directory / chunk["input_path"])
        data = {"train": [{"x_path": chunk["input_path"], "stop_seconds": -9.4}]}
        reserve_validation_audio(data)
        start = int(data["train"][0]["start_seconds"] * RATE)
        stop = int(data["train"][0]["stop_seconds"] * RATE)
        expected_chunk, _ = sf.read(source, start=chunk["start"], stop=chunk["stop"])
        np.testing.assert_allclose(x[:start], original_prefix[:10 * RATE], atol=2e-7)
        np.testing.assert_allclose(x[start:stop], np.concatenate(
            (original_prefix[10 * RATE:], expected_chunk)), atol=2e-7)
        assert not np.any(x[stop:-9 * RATE])
        np.testing.assert_allclose(x[-9 * RATE:], original_tail, atol=2e-7)
    assert workspace.project.train_input == workspace.desired_train_input()
    old_input = workspace.project.train_input
    old_dry = (workspace.directory / old_input).read_bytes()
    workspace.preferences["anchor_seconds"] = 4
    assert workspace.plan_changed()
    workspace.generate_plan()
    assert workspace.project.train_input != old_input
    assert (workspace.directory / old_input).read_bytes() == old_dry


def test_chunk_strategy_controls_are_independent_and_static_hidden(window, workspace):
    window._attach(workspace)
    window.signal_mode.setCurrentIndex(window.signal_mode.findData("standard"))
    window.signal_strategy.setCurrentIndex(window.signal_strategy.findData("chunks"))
    assert workspace.preferences["input_mode"] == "standard"
    assert workspace.preferences["signal_strategy"] == "chunks"
    assert window.custom_label.isHidden()
    assert not window.anchor_seconds.isHidden()
    assert window.anchor_seconds.isEnabled()
    window.signal_mode.setCurrentIndex(window.signal_mode.findData("custom"))
    assert not window.custom_label.isHidden()
    assert not window.anchor_seconds.isHidden()
    assert window.signal_strategy.currentData() == "chunks"
    window.capture_kind.setCurrentIndex(window.capture_kind.findData("static"))
    assert window.signal_strategy.isHidden()
    assert window.chunk_seconds.isHidden()
    assert window.anchor_seconds.isHidden()
    window.capture_kind.setCurrentIndex(window.capture_kind.findData("parametric"))
    assert not window.signal_strategy.isHidden()
    assert window.signal_strategy.currentData() == "chunks"


@pytest.mark.parametrize("delay", [-3, 0, 3])
def test_legacy_chunk_esr_reads_context_without_scoring_it(tmp_path, delay):
    import torch
    from nam.data import Dataset, XYError
    from paranam.chunk_signals import RATE
    from paranam.evaluation import chunk_esr_with_context
    from paranam.fast_cpu_training import load_capture

    frames = 12 * RATE
    boundary = frames - 9 * RATE
    nx = 6347
    dry = torch.linspace(0.1, 0.9, frames)
    wet = torch.roll(dry, delay)
    with pytest.raises(XYError, match="19200 samples"):
        Dataset(dry, wet, nx=nx, ny=None, delay=delay, sample_rate=RATE,
                start_seconds=-9.0)
    row = chunk_esr_with_context({"start_seconds": -9.0, "delay": delay}, nx, RATE)
    model_input, target = Dataset(dry, wet, nx=nx, ny=None, sample_rate=RATE, **row)[0]
    end = frames - max(0, delay)
    torch.testing.assert_close(model_input, dry[boundary - nx + 1:end])
    torch.testing.assert_close(target, dry[boundary:end])

    sf.write(tmp_path / "dry.wav", dry.numpy(), RATE, subtype="FLOAT")
    sf.write(tmp_path / "wet.wav", wet.numpy(), RATE, subtype="FLOAT")
    native_x, native_y, _ = load_capture(
        tmp_path, {**row, "x_path": "dry.wav", "y_path": "wet.wav"}, [], RATE
    )
    np.testing.assert_array_equal(native_x, model_input.numpy())
    np.testing.assert_array_equal(native_y[nx - 1:], target.numpy())


@pytest.mark.parametrize("mode, version", [("custom", 4), ("trunc", 5)])
def test_applied_chunk_plan_retains_legacy_dry_audio(workspace, mode, version):
    from paranam.chunk_signals import RATE, chunk_plan, input_signature

    sf.write(workspace.directory / "custom.wav", np.full(25 * RATE, 0.1), RATE)
    prefs = workspace.preferences
    prefs.update(input_mode=mode, custom_input="custom.wav", signal_strategy="chunks")
    prefs["chunk_applied_settings"] = input_signature(workspace.directory, prefs, version=version)
    workspace.generate_plan()
    before = workspace.project.train_input
    original = (workspace.directory / before).read_bytes()
    assert chunk_plan(workspace.directory, prefs)["esr_guard_samples"] == 0
    assert workspace.desired_train_input() == before

    prefs["anchor_seconds"] = 6
    workspace.generate_plan()
    assert chunk_plan(workspace.directory, prefs)["esr_guard_samples"] == 19200
    assert workspace.project.train_input != before
    assert (workspace.directory / before).read_bytes() == original


def test_optional_drift_capture_is_last_and_excluded_from_training(workspace):
    from nam.capture.export import build_data_config
    workspace.preferences.update(repeat_capture_reference=True, capture_order="monotonic")
    workspace.generate_plan()
    reference, = [e for e in workspace.project.entries if e.user_metadata.get("drift_reference")]
    ordered = order_captures(workspace.project.entries, workspace.controls(), "monotonic")
    assert ordered[-1] is reference
    assert reference not in workspace.training_capture_entries()
    reference.status = "captured"
    assert all(r["y_path"] != reference.y_path for r in build_data_config(workspace.project)["train"])


def test_saved_training_preset_survives_another_project(window, workspace, monkeypatch, tmp_path):
    from paranam import training_presets
    from paranam.workspace import Workspace
    window._attach(workspace)
    window.epochs.setValue(42)
    window.batch_size.setValue(3)
    window.advanced_fields["learning_rate"].setValue(.00123)
    window.advanced_fields["a2_flavor"].setCurrentIndex(2)
    monkeypatch.setattr(training_presets.QInputDialog, "getText", lambda *a: ("My tuning", True))
    window.save_training_preset()
    second = Workspace.create(tmp_path / "Other", "Other")
    window._attach(second)
    window.epochs.setValue(73)
    window.accelerator.setCurrentIndex(window.accelerator.findData("cpu"))
    field = window.saved_training_preset
    field.setCurrentIndex(field.findData("My tuning"))
    window.load_saved_training_preset()
    assert second.preferences["epochs"] == 73
    assert second.preferences["device"] == "cpu"
    assert second.training_batch_size() == 3
    assert second.training_options()["learning_rate"] == pytest.approx(.00123)
    assert second.training_options()["a2_flavor"] == "lite"
    assert window.saved_training_preset.currentData() == "My tuning"


def test_saved_presets_follow_capture_type_changes_immediately(window, workspace):
    import json
    window._attach(workspace)
    recipes = {kind: dict(capture_type=kind, epochs=42, device="colab", batch_size=3,
                         options=workspace.training_options(kind))
               for kind in ("parametric", "static")}
    window.settings.setValue("training_presets_v1", json.dumps(recipes))
    for kind in ("static", "parametric", "static"):
        window.capture_kind.setCurrentIndex(window.capture_kind.findData(kind))
        field = window.saved_training_preset
        assert [field.itemText(i) for i in range(2)] == ["Default", kind]
        window.epochs.setValue(73)
        window.accelerator.setCurrentIndex(window.accelerator.findData("cpu"))
        field.setCurrentIndex(1)
        window.load_saved_training_preset()
        assert workspace.preferences["epochs"] == 73
        assert workspace.preferences["device"] == "cpu"
        assert workspace.training_batch_size() == 3


def test_remote_chunk_package_contains_each_exact_dry_input(workspace, tmp_path, cloud_cpugrad_library):
    import json
    import zipfile
    from paranam import remote_training
    from paranam.training_queue import TrainingQueue
    from paranam.workspace import Workspace
    x = np.sin(np.arange(25 * 48000) * .03) * .1
    sf.write(workspace.directory / "custom.wav", x, 48000, subtype="PCM_24")
    workspace.preferences.update(input_mode="custom", signal_strategy="chunks", custom_input="custom.wav", device="colab")
    workspace.generate_plan()
    for entry in workspace.project.entries:
        source = workspace.directory / workspace.project.input_for_entry(entry)
        target = workspace.directory / entry.y_path
        target.parent.mkdir(parents=True, exist_ok=True)
        samples, rate = sf.read(source)
        sf.write(target, samples * .5, rate, subtype="PCM_24")
        entry.status, entry.delay = "captured", 0
    workspace.save()
    queued = TrainingQueue(tmp_path / "remote-queue").add(workspace)
    bundle = remote_training.prepare(Path(queued["job"]))
    relocated = tmp_path / "relocated"
    with zipfile.ZipFile(bundle) as archive:
        spec = json.loads(archive.read("spec.json"))
        for split in ("train", "validation", "train_evaluation"):
            for row in spec["data"][split]:
                assert "project/" + row["x_path"] in archive.namelist()
        archive.extractall(relocated)
    remote_workspace = Workspace(relocated / "project")
    assert remote_workspace.fingerprint()


@pytest.mark.parametrize("recipe", ["HyperA2", "FiLMA2 Neural", "FiLMA2 Linear"])
@pytest.mark.parametrize("flavor", ["full", "lite"])
def test_single_a2_width_forward_backward_and_weight_roundtrip(workspace, recipe, flavor):
    import torch
    from nam.capture.export import build_hyper_a2_model_config
    from nam.models.parametric import HyperA2, FiLMA2
    from paranam.recipes import FILM_PRESETS

    config = build_hyper_a2_model_config(workspace.project)["net"]["config"]
    config.update(sizes=[flavor], size=flavor)
    cls = HyperA2
    if recipe in FILM_PRESETS:
        config.pop("hypernet")
        config["conditioning"] = FILM_PRESETS[recipe]
        cls = FiLMA2
    net = cls.init_from_config(config)
    net.set_uniform_batch_params(True)
    assert net.sizes == (flavor,)
    x = torch.randn(1, net.receptive_field + 31) * .1
    params = net.nominal_params.unsqueeze(0)
    output = net.forward_sizes(x, params)
    assert output.shape == (1, 1, 32)
    output.square().mean().backward()
    assert any(p.grad is not None and torch.count_nonzero(p.grad) for p in net.parameters())
    exported = net._export_config()
    assert [c["name"] for c in exported["submodels"]] == [flavor]
    restored = cls.init_from_config(exported)
    restored.import_weights(net._export_weights())
    torch.testing.assert_close(restored.forward_sizes(x, params), output.detach(), rtol=2e-5, atol=1e-7)


@pytest.mark.parametrize("kind", ["static", "parametric"])
@pytest.mark.parametrize("flavor", ["packed", "full", "lite"])
def test_training_job_freezes_flavor_and_checks_resume(workspace, kind, flavor):
    from paranam import training
    from paranam.workspace import read_json
    workspace.preferences["capture_type"] = kind
    workspace.preferences["advanced_" + kind] = dict(a2_flavor=flavor)
    workspace.generate_plan()
    for row in workspace.project.entries:
        target = workspace.directory / row.y_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"recorded")
        row.status, row.delay = "captured", 0
    workspace.save()
    job = training.make_job(workspace)
    spec = read_json(job / "spec.json")
    assert spec["preferences"]["advanced_training"]["a2_flavor"] == flavor
    config = spec["model"]["net"]["config"]
    if kind == "static":
        assert len(config["submodels"]) == (2 if flavor == "packed" else 1)
    else:
        assert config.get("sizes", ["lite", "full"]) == (["lite", "full"] if flavor == "packed" else [flavor])
    (job / "resume-0.ckpt").touch()
    assert training.job_can_resume(workspace, job)
    workspace.preferences["advanced_" + kind]["a2_flavor"] = "lite" if flavor == "full" else "full"
    assert not training.job_can_resume(workspace, job)


@pytest.mark.parametrize("conditioning", [None, "linear", "neural"])
@pytest.mark.parametrize("flavor", ["full", "lite"])
def test_single_width_export_plays_in_native_engine(tmp_path, conditioning, flavor):
    import torch
    from nam.models.parametric import HyperA2, FiLMA2, export_parametric
    from paranam.playback import NativeModel, runtime_path
    try:
        runtime_path()
    except RuntimeError:
        pytest.skip("Build the native playback engine first")
    config = dict(sample_rate=48000, params=[dict(name="Drive", min=0, max=10, default=5)], sizes=[flavor], size=flavor)
    cls = HyperA2
    if conditioning:
        config["conditioning"] = conditioning
        cls = FiLMA2
    net = cls.init_from_config(config).eval()
    export_parametric(net, tmp_path, basename="single")
    import json
    from nam.models._from_nam import init_from_nam
    payload = json.loads((tmp_path / "single.pnam").read_text())
    restored = init_from_nam(payload)
    assert payload["architecture"] == ("FiLMA2" if conditioning else "HyperWaveNet")
    native = NativeModel(tmp_path / "single.pnam", block_size=64, lite=flavor == "lite")
    try:
        x = np.random.default_rng(42).normal(0, .1, 256).astype("float32")
        native.parameters([5.0])
        with torch.no_grad():
            expected = net(torch.from_numpy(x), torch.tensor([5.0])).numpy()
            np.testing.assert_allclose(restored(torch.from_numpy(x), torch.tensor([5.0])).numpy(), expected, atol=1e-7)
        np.testing.assert_allclose(native.process(x), expected, atol=2e-5, rtol=2e-4)
    finally:
        native.close()


@pytest.mark.parametrize("backend", ["cpu"])
@pytest.mark.parametrize("recipe", ["static", "HyperA2", "FiLMA2 Neural", "FiLMA2 Linear"])
@pytest.mark.parametrize("flavor", ["full", "lite"])
def test_real_single_width_training_exports_only_trained_model(workspace, monkeypatch, backend, recipe, flavor):
    import torch
    from nam.capture.project import atomic_write_json
    from paranam import training
    from paranam.workspace import read_json
    # CPU is a cpugrad device now; the legacy Fast CPU library is only a
    # transitional fallback until the cpugrad DSO is packaged everywhere.
    from paranam import gpugrad_model
    from paranam.fast_cpu_model import available as legacy_cpu_available
    if not (gpugrad_model.cpu_available() or legacy_cpu_available()):
        pytest.skip("Build the cpugrad CPU engine first")
    kind = "static" if recipe == "static" else "parametric"
    workspace.preferences.update(capture_type=kind, epochs=1, batch_size=1, static_batch_size=1, device=backend)
    workspace.preferences["advanced_" + kind] = dict(a2_flavor=flavor, hypernetwork_recipe="HyperA2" if kind == "static" else recipe,
        ny=32, fit_mrstft=False, waveform_loss="mse", hypernetwork_mode="low_rank", hypernetwork_rank=2,
        hypernetwork_hidden_size=4, cudnn_benchmark=False)
    workspace.generate_plan()
    x = (.1 * np.sin(np.arange(6500) * .03)).astype("float32")
    sf.write(workspace.directory / "tiny.wav", x, 48000, subtype="PCM_24")
    for row in workspace.project.entries:
        path = workspace.directory / row.y_path
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, np.tanh(2*x), 48000, subtype="PCM_24")
        row.status, row.delay = "captured", 0
    workspace.save()
    job = training.make_job(workspace)
    spec = read_json(job / "spec.json")
    train = next(e for e in workspace.project.entries if e.split == "train")
    validation = next(e for e in workspace.project.entries if e.split == "validation")
    params = {} if kind == "static" else {"params": train.params}
    spec["data"] = dict(type="dataset" if kind == "static" else "parametric",
        common=dict(x_path="tiny.wav", delay=0, ny=32, require_input_pre_silence=None),
        train=[dict(y_path=train.y_path, **params)],
        validation=[dict(y_path=validation.y_path, **params)],
        train_evaluation=[dict(y_path=train.y_path, ny=None, **params)])
    spec["learning"]["trainer"].update(limit_train_batches=1, limit_val_batches=1)
    atomic_write_json(job / "spec.json", spec)
    monkeypatch.setattr("nam.models.base._Base._metadata_loudness", lambda *a, **k: -20.)
    monkeypatch.setattr("nam.models.base._Base._metadata_gain", lambda *a, **k: .5)
    monkeypatch.chdir(workspace.directory)
    from paranam.fast_cpu_training import run
    run(job)
    progress = training.job_progress(job)
    assert progress["status"] == "completed", progress
    payload = read_json(Path(progress["export"]))
    assert payload["architecture"] == ("WaveNet" if kind == "static" else "HyperWaveNet" if recipe == "HyperA2" else "FiLMA2")
    assert "submodels" not in payload["config"]
    assert payload["config"]["layers"][0]["channels"] == (3 if flavor == "lite" else 8)


def test_capture_pass_preference_does_not_change_plan(window, workspace):
    workspace.generate_plan()
    window._attach(workspace)
    before = [e.model_dump() for e in workspace.project.entries]
    for count in (2, 4, 1):
        window.capture_passes.setCurrentIndex(window.capture_passes.findData(count))
        assert workspace.preferences["capture_passes"] == count
        assert [e.model_dump() for e in workspace.project.entries] == before
        assert not workspace.plan_changed()
    headers = [window.capture_table.horizontalHeaderItem(i).text()
               for i in range(window.capture_table.columnCount())]
    assert headers[-2:] == ["Passes", "Replicate ESR"]
    assert window.capture_passes.minimumHeight() == window.capture_order.minimumHeight()
    assert window.capture_passes.maximumHeight() == window.capture_order.maximumHeight()
    assert window.capture_passes.styleSheet() == window.capture_order.styleSheet()


def test_training_preset_default_and_unsaved_tracking(window, workspace, monkeypatch):
    from paranam import training_presets
    from paranam.workspace import new_project_training_defaults

    window._attach(workspace)
    field = window.saved_training_preset
    window.reset_advanced_options()
    assert field.currentText() == "Default"
    for button in (window.save_training_preset_button, window.delete_training_preset_button):
        assert button.minimumSize() == button.maximumSize()
        assert button.width() <= 105
    form = window.advanced_panel.layout()
    assert form.itemAt(0, form.ItemRole.LabelRole).widget().text() == "Training preset"
    assert form.labelForField(window.advanced_fields["a2_flavor"]).text() == "Model size"
    window.epochs.setValue(87)
    window.accelerator.setCurrentIndex(window.accelerator.findData("cpu"))
    assert field.currentText() == "Default"
    window.batch_size.setValue(3)
    assert field.currentText() == "(not saved)"
    monkeypatch.setattr(training_presets.QInputDialog, "getText", lambda *a: ("Small batch", True))
    window.save_training_preset()
    assert field.currentText() == "Small batch"
    saved = window.training_presets()["Small batch"]
    assert "epochs" not in saved and "device" not in saved
    window.advanced_fields["learning_rate"].setValue(.00123)
    assert field.currentText() == "(not saved)"
    window.advanced_fields["weight_decay"].setValue(0.01)
    field.setCurrentIndex(field.findText("Default"))
    window.load_saved_training_preset()
    assert field.currentText() == "Default"
    assert workspace.training_batch_size() == new_project_training_defaults("parametric")[0]
    assert window.advanced_fields["weight_decay"].value() == 0.000040000000
    assert workspace.training_options()["weight_decay"] == 0.000040000000
    assert workspace.preferences["epochs"] == 200
    assert workspace.preferences["device"] == "cpu"
    field.setCurrentIndex(field.findText("Small batch"))
    window.load_saved_training_preset()
    assert field.currentText() == "Small batch"
    assert workspace.training_batch_size() == 3


def test_add_to_queue_is_compact_training_footer_action(window, workspace):
    from PySide6.QtWidgets import QSizePolicy

    window._attach(workspace)
    window.navigate(3)
    footer = window.footer_bar.itemAt(1).layout()
    assert footer.indexOf(window.back_button) == 0
    assert footer.indexOf(window.train_button) == footer.count() - 1
    assert window.train_button.text() == "Add to queue"
    assert window.train_button.sizePolicy().horizontalPolicy() == QSizePolicy.Policy.Fixed
    assert not window.train_button.isHidden()
    assert window.next_button.isHidden()
    window.navigate(2)
    assert window.train_button.isHidden()
    assert not window.next_button.isHidden()
    window.navigate(4)
    assert window.train_button.isHidden()


def test_custom_anchor_and_chunk_lengths_are_bounded_by_same_input(window, workspace):
    from paranam.chunk_signals import RATE, chunk_plan, ensure_chunk

    source = np.sin(np.arange(13 * RATE) * .03) * .1
    sf.write(workspace.directory / "selected.wav", source, RATE, subtype="FLOAT")
    workspace.preferences.update(input_mode="custom", parametric_input_mode="custom",
                                 custom_input="selected.wav", signal_strategy="chunks")
    window._attach(workspace)
    assert not hasattr(window, "chunk_anchor_button")
    assert not window.anchor_seconds.isHidden()
    assert window.anchor_seconds.value() == 10
    assert window.anchor_seconds.maximum() == 12
    assert window.chunk_seconds.maximum() == 3
    window.anchor_seconds.setValue(4)
    assert window.chunk_seconds.maximum() == 9
    window.chunk_seconds.setValue(100)
    assert window.chunk_seconds.value() == 9
    workspace.preferences["chunk_anchor"] = "missing.wav"  # obsolete, ignored
    manifest = chunk_plan(workspace.directory, workspace.preferences)
    assert manifest["anchor_samples"] == 4 * RATE
    assert manifest["chunk_samples"] == 9 * RATE
    assert manifest["chunks"][0]["start"] == 4 * RATE
    x, _ = sf.read(workspace.directory / ensure_chunk(workspace.directory, workspace.preferences, manifest, 0))
    np.testing.assert_allclose(x[10 * RATE:14 * RATE], source[:4 * RATE], atol=2e-7)
    np.testing.assert_allclose(x[14 * RATE:23 * RATE], source[4 * RATE:], atol=2e-7)
    sf.write(workspace.directory / "shorter.wav", source[:7 * RATE], RATE, subtype="FLOAT")
    workspace.preferences["custom_input"] = "shorter.wav"
    window.save_preferences()
    assert window.anchor_seconds.maximum() == 6
    assert window.chunk_seconds.maximum() == window.chunk_seconds.value() == 3
    workspace.preferences["chunk_seconds"] = 900
    manifest = chunk_plan(workspace.directory, workspace.preferences)
    assert manifest["anchor_samples"] == 4 * RATE
    assert manifest["chunk_samples"] == 3 * RATE
    window.anchor_seconds.setValue(100)
    assert window.anchor_seconds.value() == 6
    assert window.chunk_seconds.maximum() == 1


@pytest.mark.parametrize("takes,chunks", [(2, 10), (3, 10), (12, 5), (15, 5), (1, 7)])
def test_chunk_assignment_spreads_sparse_plans_and_balances_repeated_chunks(takes, chunks):
    from collections import Counter
    from paranam.chunk_signals import _balanced_indices

    indices = _balanced_indices(takes, chunks)
    assert len(indices) == takes
    assert all(0 <= i < chunks for i in indices)
    counts = Counter(indices)
    assert max(counts.get(i, 0) for i in range(chunks)) - min(
        counts.get(i, 0) for i in range(chunks)) <= 1
    if 1 < takes < chunks:
        assert indices[0] == 0 and indices[-1] == chunks - 1
        gaps = np.diff(indices)
        assert max(gaps) - min(gaps) <= 1


def test_unstable_chunk_capture_replacement_keeps_exact_dry_input(workspace):
    from nam.capture.project import classify_capture
    from paranam.chunk_signals import RATE

    sf.write(workspace.directory / "selected.wav", np.sin(np.arange(25 * RATE) * .03) * .1,
             RATE, subtype="FLOAT")
    workspace.preferences.update(input_mode="custom", signal_strategy="chunks",
                                 custom_input="selected.wav", chunk_seconds=10, n_train=5)
    workspace.generate_plan()
    original = next(row for row in workspace.project.entries if row.split == "train")
    replacement, added = classify_capture(workspace.project, original, "avoid")
    assert added
    for row in added:
        if row.split == "train":
            assert row.input_path == original.input_path
            assert row.user_metadata["input_chunk"] == original.user_metadata["input_chunk"]
            assert replacement.input_for_entry(row) == original.input_path



def test_recheck_backfills_missing_replicate_esr_in_capture_table(window, workspace, monkeypatch):
    from nam.capture.project import load_project

    rate = 48000
    a = np.random.default_rng(42).normal(0, .03, 9*rate).astype("float32")
    x = np.concatenate((a, np.zeros(2*rate, dtype="float32"), a))
    y = x.copy()
    y[:len(a)] *= 1.2
    entry = next(e for e in workspace.project.entries if e.split == "train")
    entry.input_path = "test-repeated-input.wav"
    sf.write(workspace.directory / entry.input_path, x, rate, subtype="FLOAT")
    path = workspace.directory / entry.y_path
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, y, rate, subtype="FLOAT")
    entry.status, entry.delay, entry.qa = "captured", 0, None
    workspace.project.sample_rate = rate
    workspace.save()
    window._attach(workspace)

    def displayed():
        row = next(i for i, e in enumerate(window._capture_entries) if e.y_path == entry.y_path)
        return window.capture_table.item(row, window.capture_table.columnCount()-1).text()

    assert displayed() == "—"
    assert window.recheck_captures_button.isEnabled()
    # Execute the same worker callable synchronously without requiring hardware.
    monkeypatch.setattr(window, "run_audio", lambda operation, done: done(operation(None, None)))
    window.recheck_captures_button.click()
    assert float(displayed()) == pytest.approx(.04, abs=1e-6)
    saved = next(e for e in load_project(workspace.directory).entries if e.y_path == entry.y_path)
    assert saved.qa.replicate_esr == pytest.approx(.04, abs=1e-7)
    assert saved.status == "captured" and saved.delay == 0


@pytest.mark.parametrize("legacy", [False, True])
def test_chunk_plan_survives_copy_with_changed_timestamp(workspace, tmp_path, legacy):
    import os
    import shutil
    from paranam.chunk_signals import RATE, input_signature
    from paranam.workspace import Workspace

    source = workspace.directory / "custom.wav"
    sf.write(source, np.linspace(-0.2, 0.2, 25 * RATE), RATE, subtype="FLOAT")
    prefs = workspace.preferences
    prefs.update(input_mode="custom", signal_strategy="chunks", custom_input="custom.wav",
                 n_train=5)
    if legacy:
        signature = input_signature(workspace.directory, prefs)
        signature.pop("source_sha256")
        stat = source.stat()
        signature["custom_input_stat"] = [stat.st_size, stat.st_mtime_ns]
        prefs["chunk_applied_settings"] = signature
    workspace.generate_plan()
    if legacy:
        # Simulate the timestamp-only signature written by older versions.
        prefs["chunk_applied_settings"].pop("source_sha256")
    before = workspace.project.train_input
    rows = [e for e in workspace.project.entries if e.split == "train"]
    for row in rows:
        row.status = "captured"
        row.delay = 0
        wet = workspace.directory / row.y_path
        wet.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(workspace.directory / row.input_path, wet)
    workspace.save()

    copied = tmp_path / "copied-project"
    shutil.copytree(workspace.directory, copied)
    copied_source = copied / "custom.wav"
    stat = copied_source.stat()
    os.utime(copied_source, ns=(stat.st_atime_ns, stat.st_mtime_ns + 2_000_000_000))
    reopened = Workspace(copied)
    assert not reopened.plan_changed()
    assert reopened.desired_train_input() == before
    assert [e.input_path for e in reopened.project.entries if e.split == "train"] == [e.input_path for e in rows]
    assert len(reopened.project.captured_entries()) == len(workspace.project.captured_entries())
    sf.write(copied_source, np.full(25 * RATE, 0.3), RATE, subtype="FLOAT")
    assert reopened.plan_changed()
